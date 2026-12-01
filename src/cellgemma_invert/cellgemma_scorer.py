"""CellGemma scorer: the GPU-side half of the package.

Two-stage pipeline from the model card: generate ranked residual DEGs, then
reconstruct continuous log fold changes with the dataset's ExpressionDecoder.

Nothing here is imported at package import time. On a host without torch, the
search layer, the mock scorer and the test suite all still work.
"""

from __future__ import annotations

from typing import Sequence

from .prompting import (  # re-exported for callers that imported them from here
    MODEL_ID,
    PREAMBLE,
    TOP_K_GENES,
    build_prompt,
    parse_gene_lists,
    prepare_baseline,
    wrap_turn,
)
from .types import Baseline, Perturbation, Prediction, PredictionSet

__all__ = ["CellGemmaScorer", "MODEL_ID", "PREAMBLE", "TOP_K_GENES", "build_prompt"]


def _resolve_pad_token(tokenizer) -> None:
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"


class CellGemmaScorer:
    """Runs CellGemma in-process on one dataset's decoder.

    Args:
        dataset: decoder name, e.g. ``tahoe``, ``k562``, ``replogle``, ``tisch``.
        use_decoder: when False, scores fall back to positional ``rank`` mode.
        device: passed to ``device_map``; ``None`` means auto-placement on GPU.
    """

    def __init__(
        self,
        dataset: str,
        *,
        use_decoder: bool = True,
        model_id: str = MODEL_ID,
        device: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from .decoder import load_decoder

        self._torch = torch
        self.dataset = dataset
        self.mode = "decoder" if use_decoder else "rank"
        self.model_id = model_id

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        _resolve_pad_token(self.tokenizer)
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CellGemma needs a CUDA device; torch.cuda.is_available() is False"
            )
        device_map = device or "auto"
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, device_map=device_map, dtype=torch.bfloat16
            ).eval()
        except TypeError:  # transformers < 4.56 spells it torch_dtype
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, device_map=device_map, torch_dtype=torch.bfloat16
            ).eval()

        # device_map=None silently loads to CPU, and 8k-token generation on CPU
        # looks identical to a hang. Fail loudly instead.
        self.device = next(self.model.parameters()).device
        if self.device.type != "cuda":
            raise RuntimeError(
                f"weights loaded on {self.device}; pass device='cuda:0' or check the CUDA install"
            )

        self.decoder = None
        self.mean_deltas: dict[str, float] | None = None
        if use_decoder:
            self.decoder, self.mean_deltas = load_decoder(model_id, dataset)

        self._baseline: Baseline | None = None
        self._prepared: dict | None = None

    def score_batch(
        self,
        baseline: Baseline,
        perturbations: Sequence[Perturbation],
        *,
        max_new_tokens: int = 8192,
        samples: int = 1,
    ) -> list[PredictionSet]:
        prepared = self._prepare(baseline)
        prompts = [
            build_prompt(p.prompt_text(), prepared["source"], prepared["mean_global"])
            for p in perturbations
        ]
        per_sample_texts = self._generate(prompts, max_new_tokens, samples)
        return [
            PredictionSet(samples=[self._parse(text, prepared) for text in row])
            for row in per_sample_texts
        ]

    def _prepare(self, baseline: Baseline) -> dict:
        if self._baseline is baseline and self._prepared is not None:
            return self._prepared

        import numpy as np

        prepared = prepare_baseline(baseline, self.mean_deltas)
        prepared["control_np"] = np.asarray(prepared["control"], dtype=np.float32)
        prepared["mean_expr_np"] = np.asarray(prepared["mean_expr"], dtype=np.float32)
        self._baseline = baseline
        self._prepared = prepared
        return prepared

    def _generate(
        self, prompts: list[str], max_new_tokens: int, samples: int
    ) -> list[list[str]]:
        torch = self._torch
        eot_id = self.tokenizer.convert_tokens_to_ids("<turn|>")
        rows: list[list[str]] = []
        for _ in range(max(samples, 1)):
            inputs = self.tokenizer(
                [wrap_turn(p) for p in prompts],
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(self.model.device)
            prompt_len = inputs["input_ids"].shape[1]
            with torch.no_grad():
                generated = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.7,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=[self.tokenizer.eos_token_id, eot_id],
                )
            rows.append(
                self.tokenizer.batch_decode(
                    generated[:, prompt_len:], skip_special_tokens=True
                )
            )
        return [list(column) for column in zip(*rows)]

    def _parse(self, text: str, prepared: dict) -> Prediction:
        up, down = parse_gene_lists(text, prepared["index"])
        if self.decoder is None:
            return Prediction(up=up, down=down, lfc=None, raw=text)
        return Prediction(
            up=up,
            down=down,
            lfc=self._reconstruct(up, down, prepared),
            mean_shift=prepared["mean_shift"],
            raw=text,
        )

    def _reconstruct(self, up: list[str], down: list[str], prepared: dict) -> dict[str, float]:
        from .decoder import reconstruct_lfc

        return reconstruct_lfc(self.decoder, up, down, prepared)
