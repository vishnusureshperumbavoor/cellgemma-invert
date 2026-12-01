"""Scorer protocol and the deterministic mock used by tests and dry runs.

A scorer owns everything expensive and model-specific: tokenising, generating,
parsing and (optionally) decoding. It returns *per-sample* predictions; the
search layer aggregates, because only the search layer knows the objective.
"""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

from .types import Baseline, Perturbation, Prediction, PredictionSet, ScoreMode


@runtime_checkable
class Scorer(Protocol):
    mode: ScoreMode

    def score_batch(
        self,
        baseline: Baseline,
        perturbations: Sequence[Perturbation],
        *,
        max_new_tokens: int,
        samples: int,
    ) -> list[PredictionSet]: ...


class MockScorer:
    """Deterministic stand-in for the real model.

    `effects` maps a perturbation id to a sparse gene -> log-fold-change dict;
    unspecified ids predict no change. This is enough to exercise pruning,
    ranking, caching and reporting without a GPU.
    """

    mode: ScoreMode = "decoder"

    def __init__(
        self,
        effects: dict[str, dict[str, float]] | None = None,
        stability: float = 1.0,
    ) -> None:
        self.effects = {
            pid: {g.upper(): float(v) for g, v in m.items()}
            for pid, m in (effects or {}).items()
        }
        self.stability = stability

    def score_batch(
        self,
        baseline: Baseline,
        perturbations: Sequence[Perturbation],
        *,
        max_new_tokens: int,
        samples: int,
    ) -> list[PredictionSet]:
        return [self._predict(p, samples) for p in perturbations]

    def _predict(self, perturbation: Perturbation, samples: int) -> PredictionSet:
        effects = self.effects.get(perturbation.id, {})
        up = sorted((g for g, v in effects.items() if v > 0), key=lambda g: -effects[g])
        down = sorted((g for g, v in effects.items() if v < 0), key=lambda g: effects[g])
        pred = Prediction(up=up, down=down, lfc=dict(effects))
        return PredictionSet(samples=[pred for _ in range(max(samples, 1))])
