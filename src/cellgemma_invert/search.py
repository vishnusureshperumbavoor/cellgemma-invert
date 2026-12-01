"""Two-phase inverse screen.

Phase 1 (coarse) draws a short sample per candidate and ranks by the objective.
Phase 2 (fine) re-scores only the survivors with the full token budget and
multiple samples. A full genome-wide + chemical sweep is ~35k candidates, so the
coarse pass is where the compute decision is made: everything after it is cheap.

Every scored candidate is appended to a JSONL cache, so a killed 6-hour run
resumes instead of restarting. Failures are isolated per candidate so one OOM
does not lose the batch.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Sequence

from .objectives import Objective
from .scorers import Scorer
from .types import Baseline, Direction, Perturbation, PredictionSet, ScoreMode

Progress = Callable[[str, int, int], None]


@dataclass
class Result:
    perturbation: Perturbation
    score: float
    stability: float
    phase: str
    effect: float | None = None

    def rank_key(self) -> tuple:
        # Highest effect first; ties broken by agreement across samples, then id
        # so the output is deterministic (important for diffing runs).
        return (-self.score, -self.stability, self.perturbation.id)

    def to_row(self) -> dict:
        p = self.perturbation
        return {
            "id": p.id,
            "kind": p.kind,
            "name": p.name,
            "smiles": p.smiles,
            "concentration_uM": p.concentration_uM,
            "kg_sentence": p.kg_sentence,
            "score": self.score,
            "stability": self.stability,
            "effect": self.effect,
        }


@dataclass
class ScreenConfig:
    target: str
    direction: Direction = "up"
    samples: int = 3
    batch_size: int = 8
    coarse_tokens: int = 256
    fine_tokens: int = 8192
    keep_fraction: float = 0.15
    min_keep: int = 25
    min_effect: float | None = None
    cache: Path | None = None


def screen(
    scorer: Scorer,
    baseline: Baseline,
    perturbations: Sequence[Perturbation],
    cfg: ScreenConfig,
    *,
    progress: Progress | None = None,
    errors: list[dict] | None = None,
) -> list[Result]:
    """Rank `perturbations` by predicted effect on `cfg.target`."""
    obj = Objective(cfg.target, cfg.direction)
    cache = _JsonlCache(cfg.cache, cfg.target, cfg.direction) if cfg.cache else _NullCache()
    collected: list[dict] = errors if errors is not None else []

    final: dict[str, Result] = {}
    coarse: list[Result] = []
    pending: list[Perturbation] = []

    for perturbation in perturbations:
        cached_fine = cache.get(perturbation.id, "fine")
        if cached_fine is not None:
            final[perturbation.id] = cached_fine
            continue
        cached_coarse = cache.get(perturbation.id, "coarse")
        if cached_coarse is not None:
            coarse.append(cached_coarse)
        else:
            pending.append(perturbation)

    done = 0
    for batch in _chunks(pending, cfg.batch_size):
        coarse.extend(
            _score_batch(
                scorer, baseline, batch, obj, cfg, "coarse", cfg.coarse_tokens, 1,
                cache, collected,
            )
        )
        done += len(batch)
        if progress:
            progress("coarse", done, len(pending))

    keep = max(cfg.min_keep, math.ceil(cfg.keep_fraction * len(coarse)))
    survivors = sorted(coarse, key=Result.rank_key)[:keep]

    done = 0
    for batch in _chunks(survivors, cfg.batch_size):
        for result in _score_batch(
            scorer, baseline, [r.perturbation for r in batch], obj, cfg,
            "fine", cfg.fine_tokens, cfg.samples, cache, collected,
        ):
            final[result.perturbation.id] = result
        done += len(batch)
        if progress:
            progress("fine", done, len(survivors))

    ranked = sorted(final.values(), key=Result.rank_key)
    if cfg.min_effect is not None:
        ranked = [r for r in ranked if r.score > cfg.min_effect]
    return ranked


# --------------------------------------------------------------------- scoring


def _score_batch(
    scorer: Scorer,
    baseline: Baseline,
    batch: Sequence[Perturbation],
    obj: Objective,
    cfg: ScreenConfig,
    phase: str,
    max_new_tokens: int,
    samples: int,
    cache,
    errors: list[dict],
) -> list[Result]:
    try:
        predictions = scorer.score_batch(
            baseline, batch, max_new_tokens=max_new_tokens, samples=samples
        )
        if len(predictions) != len(batch):
            raise RuntimeError(
                f"scorer returned {len(predictions)} predictions for {len(batch)} perturbations"
            )
    except Exception as err:  # noqa: BLE001 - one bad candidate must not kill the run
        if len(batch) == 1:
            errors.append({"phase": phase, "id": batch[0].id, "error": str(err)})
            return []
        # Retry one at a time to find the offender, then re-raise-free continue.
        out: list[Result] = []
        for perturbation in batch:
            out.extend(
                _score_batch(
                    scorer, baseline, [perturbation], obj, cfg, phase,
                    max_new_tokens, samples, cache, errors,
                )
            )
        return out

    results: list[Result] = []
    for perturbation, prediction_set in zip(batch, predictions):
        score, stability, effect = _aggregate(prediction_set, obj, scorer.mode)
        result = Result(perturbation, score, stability, phase, effect)
        cache.put(perturbation.id, phase, result)
        results.append(result)
    return results


def _aggregate(
    prediction_set: PredictionSet, obj: Objective, mode: ScoreMode
) -> tuple[float, float, float | None]:
    samples = prediction_set.samples
    if not samples:
        return 0.0, 0.0, None
    scores = [obj.score(sample, mode) for sample in samples]
    stability = sum(1.0 for sample in samples if obj.hit(sample)) / len(samples)
    effects = []
    for sample in samples:
        if sample.lfc is None:
            continue
        value = sample.lfc.get(obj.symbol)
        if value is None:
            value = (sample.mean_shift or {}).get(obj.symbol)
        if value is not None:
            effects.append(float(value))
    effect = sum(effects) / len(effects) if effects else None
    return sum(scores) / len(scores), stability, effect


# ------------------------------------------------------------------------ cache


class _NullCache:
    def get(self, perturbation_id: str, phase: str) -> Result | None:
        return None

    def put(self, perturbation_id: str, phase: str, result: Result) -> None:
        return None


class _JsonlCache:
    """Append-only cache keyed by (objective, candidate, phase)."""

    def __init__(self, path: Path, target: str, direction: Direction) -> None:
        self.path = Path(path)
        self.key = f"{target.upper()}|{direction}"
        self.rows: dict[tuple[str, str], Result] = {}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # a torn final line from a killed run
            if row.get("key") != self.key:
                continue
            self.rows[(row["id"], row["phase"])] = _result_from_row(row)

    def get(self, perturbation_id: str, phase: str) -> Result | None:
        return self.rows.get((perturbation_id, phase))

    def put(self, perturbation_id: str, phase: str, result: Result) -> None:
        self.rows[(perturbation_id, phase)] = result
        row = {"key": self.key, "phase": phase, **result.to_row()}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")


def _result_from_row(row: dict) -> Result:
    perturbation = Perturbation(
        id=row["id"],
        kind=row["kind"],
        name=row["name"],
        smiles=row.get("smiles"),
        concentration_uM=row.get("concentration_uM"),
        kg_sentence=row.get("kg_sentence"),
    )
    return Result(
        perturbation=perturbation,
        score=float(row["score"]),
        stability=float(row["stability"]),
        phase=row["phase"],
        effect=None if row.get("effect") is None else float(row["effect"]),
    )


def _chunks(items: Sequence, size: int) -> Iterator[Sequence]:
    for start in range(0, len(items), max(size, 1)):
        yield items[start : start + size]


def load_results(
    path: Path | str, target: str, direction: Direction, phase: str = "fine"
) -> list[Result]:
    """Re-read a finished run's cache without touching the model."""
    cache = _JsonlCache(Path(path), target, direction)
    rows = [r for (_, row_phase), r in cache.rows.items() if row_phase == phase]
    return sorted(rows, key=Result.rank_key)

