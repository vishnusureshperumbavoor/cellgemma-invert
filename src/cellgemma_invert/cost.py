"""Cost model for a screen.

A full sweep is ~35k candidates, and at 8k generated tokens each the difference
between "overnight" and "a week" is entirely in batching and pruning. Numbers are
estimates; measure your own with one timed batch and pass them in.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class CostModel:
    # Defaults are the numbers measured on an A30 (see README): ~105 decode
    # tokens/s for one sequence, and batching did not help at 24 GB.
    batch_size: int = 1
    prefill_tokens_per_sec: float = 8_000.0  # prefill is not the bottleneck
    decode_tokens_per_sec: float = 105.0     # measured, single stream


@dataclass
class Estimate:
    candidates: int
    survivors: int
    samples: int
    prompt_tokens: int
    coarse_tokens: int
    fine_tokens: int
    coarse_seconds: float
    fine_seconds: float
    total_seconds: float

    def as_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        return (
            f"{self.candidates} candidates -> {self.survivors} survivors "
            f"x {self.samples} samples; "
            f"coarse {_human(self.coarse_seconds)}, "
            f"fine {_human(self.fine_seconds)}, "
            f"total {_human(self.total_seconds)}"
        )


def estimate(
    candidates: int,
    *,
    keep_fraction: float = 0.15,
    min_keep: int = 25,
    samples: int = 3,
    prompt_tokens: int = 2_100,
    coarse_tokens: int = 256,
    fine_tokens: int = 8192,
    cost: CostModel | None = None,
) -> Estimate:
    cost = cost or CostModel()
    survivors = min(candidates, max(min_keep, math.ceil(keep_fraction * candidates)))

    def wall(sequences: int, decode_tokens: int) -> float:
        batches = math.ceil(sequences / max(cost.batch_size, 1))
        per_batch = prompt_tokens / cost.prefill_tokens_per_sec + (
            decode_tokens / cost.decode_tokens_per_sec
        )
        return batches * per_batch

    coarse_seconds = wall(candidates, coarse_tokens)
    fine_seconds = wall(survivors * samples, fine_tokens)
    return Estimate(
        candidates=candidates,
        survivors=survivors,
        samples=samples,
        prompt_tokens=prompt_tokens,
        coarse_tokens=coarse_tokens,
        fine_tokens=fine_tokens,
        coarse_seconds=coarse_seconds,
        fine_seconds=fine_seconds,
        total_seconds=coarse_seconds + fine_seconds,
    )


def _human(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.0f}m"
    return f"{seconds / 3600:.1f}h"
