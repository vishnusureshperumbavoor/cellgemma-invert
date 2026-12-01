"""Scorer backed by any OpenAI-compatible ``/v1/completions`` server.

Why this exists: batching inside transformers made things *worse* on a 24 GB
A30 (see README), because the card is bandwidth-bound. Continuous batching is
the only fix that scales, and vLLM, SGLang, TGI and LM Studio all speak this
protocol - so one client covers them.

The client is stdlib-only (urllib), so a laptop can drive a remote GPU without
installing torch.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Sequence

from .prompting import MODEL_ID, build_prompt, parse_gene_lists, prepare_baseline, wrap_turn
from .types import Baseline, Perturbation, Prediction, PredictionSet


class HttpScorer:
    """Talks to a served CellGemma.

    Args:
        base_url: server root, with or without a trailing ``/v1``.
        model: the served model name (vLLM uses the path it was started with).
        dataset: decoder name. When given, LFCs are reconstructed locally with
            the small MLP; otherwise scores are positional ``rank`` mode.
        api_key: sent as a bearer token when set.
    """

    def __init__(
        self,
        base_url: str,
        model: str = MODEL_ID,
        *,
        api_key: str | None = None,
        dataset: str | None = None,
        temperature: float = 0.7,
        timeout: float = 900.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        if not self.base_url.endswith("/v1"):
            self.base_url += "/v1"
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.timeout = timeout

        self.mode = "rank"
        self.decoder = None
        self.mean_deltas: dict[str, float] | None = None
        if dataset is not None:
            from .decoder import load_decoder

            self.decoder, self.mean_deltas = load_decoder(MODEL_ID, dataset)
            self.mode = "decoder"

        self._baseline_key: int | None = None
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
        columns = [self._complete(prompts, max_new_tokens) for _ in range(max(samples, 1))]
        per_item = [list(row) for row in zip(*columns)]
        return [
            PredictionSet(samples=[self._parse(text, prepared) for text in texts])
            for texts in per_item
        ]

    # ----------------------------------------------------------------- private

    def _prepare(self, baseline: Baseline) -> dict:
        if self._prepared is not None and self._baseline_key == id(baseline):
            return self._prepared
        import numpy as np

        prepared = prepare_baseline(baseline, self.mean_deltas)
        prepared["control_np"] = np.asarray(prepared["control"], dtype=np.float32)
        prepared["mean_expr_np"] = np.asarray(prepared["mean_expr"], dtype=np.float32)
        self._baseline_key = id(baseline)
        self._prepared = prepared
        return prepared

    def _complete(self, prompts: list[str], max_new_tokens: int) -> list[str]:
        body = {
            "model": self.model,
            "prompt": [wrap_turn(p) for p in prompts],
            "max_tokens": max_new_tokens,
            "temperature": self.temperature,
            "stop": ["<turn|>"],
        }
        request = urllib.request.Request(
            f"{self.base_url}/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", "replace")[:500]
            raise RuntimeError(f"{self.base_url} returned {err.code}: {detail}") from err
        except urllib.error.URLError as err:
            raise RuntimeError(f"cannot reach {self.base_url}: {err.reason}") from err

        choices = payload.get("choices") or []
        if len(choices) != len(prompts):
            raise RuntimeError(
                f"expected {len(prompts)} choices, got {len(choices)}: {str(payload)[:300]}"
            )
        return [choice.get("text", "") for choice in choices]

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _parse(self, text: str, prepared: dict) -> Prediction:
        up, down = parse_gene_lists(text, prepared["index"])
        if self.decoder is None:
            return Prediction(up=up, down=down, lfc=None, raw=text)
        from .decoder import reconstruct_lfc

        return Prediction(
            up=up,
            down=down,
            lfc=reconstruct_lfc(self.decoder, up, down, prepared),
            mean_shift=prepared["mean_shift"],
            raw=text,
        )
