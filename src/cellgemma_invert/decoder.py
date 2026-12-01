"""Stage 2 of CellGemma: the dataset-specific ExpressionDecoder.

Ported from the reference implementation in the model card. `torch` is imported
at module scope on purpose: this module is only ever reached through
`cellgemma_scorer`, which already requires the full stack.
"""

from __future__ import annotations

import json

import torch
import safetensors.torch
from huggingface_hub import hf_hub_download
from torch import nn


class ExpressionDecoder(nn.Module):
    """MLP that predicts expression change relative to baseline.

    The raw output goes through an ELU-like activation scaled by the control
    expression, which keeps negative deltas above baseline so predicted
    expression never goes negative.
    """

    def __init__(self, input_dim: int, hidden_dims: list[int], max_exp_arg: float = 88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers, width = [self.bn0], input_dim + 1
        for hidden in hidden_dims:
            layers += [nn.Linear(width, hidden), nn.ReLU()]
            width = hidden
        self.mlp = nn.Sequential(*layers, nn.Linear(width, 1))

    def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def load_hf_json(model_id: str, filename: str) -> dict:
    with open(hf_hub_download(model_id, filename), encoding="utf-8") as handle:
        return json.load(handle)


def load_decoder(model_id: str, dataset: str) -> tuple[ExpressionDecoder, dict[str, float]]:
    """Load `decoders/<dataset>/` and its global mean deltas."""
    config = load_hf_json(model_id, f"decoders/{dataset}/config.json")
    decoder = ExpressionDecoder(config["input_dim"], config["hidden_dims"])
    weights = hf_hub_download(model_id, f"decoders/{dataset}/model.safetensors")
    decoder.load_state_dict(safetensors.torch.load_file(weights))
    mean_deltas = load_hf_json(model_id, f"decoders/{dataset}/mean_delta_global.json")
    return decoder.eval(), {k.upper(): float(v) for k, v in mean_deltas.items()}


def reconstruct_lfc(decoder, up: list[str], down: list[str], prepared: dict) -> dict[str, float]:
    """Map a ranked gene list to LFCs for exactly the genes that moved.

    `prepared` must carry `genes`, `index`, `control_np` and `mean_expr_np`.
    Genes absent from the list sit at their mean-shift value, so the returned
    dict stays sparse instead of materialising ~20k floats per sample.
    """
    import numpy as np

    index = prepared["index"]
    control = np.asarray(prepared["control_np"], dtype=np.float32)
    mean_expr = np.asarray(prepared["mean_expr_np"], dtype=np.float32)
    lfc: dict[str, float] = {}
    if not up and not down:
        return lfc

    task_one_hot = [0.0] * 7 + [1.0]  # mean_global residual task
    feats, ctrl_vals, idxs = [], [], []
    for is_up, gene_list in ((1.0, up), (0.0, down)):
        for rank, gene in enumerate(gene_list):
            idx = index[gene]
            feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_one_hot)
            ctrl_vals.append(float(mean_expr[idx]))
            idxs.append(idx)

    with torch.no_grad():
        deltas = decoder(torch.tensor(feats), torch.tensor(ctrl_vals))
    residual = deltas.cpu().numpy().reshape(-1)
    for idx, delta in zip(idxs, residual):
        gene = prepared["genes"][idx]
        lfc[gene] = float(mean_expr[idx] + delta - control[idx])
    return lfc
