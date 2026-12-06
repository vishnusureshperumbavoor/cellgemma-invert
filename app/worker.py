"""One worker thread, one GPU, jobs run in arrival order.

A second worker would fight the first for VRAM, and the model card's own
guidance is one process per GPU. Queueing is the honest design.
"""

from __future__ import annotations

import json
import threading
import traceback
from pathlib import Path
from typing import Any

from cellgemma_invert.candidates import write_csv
from cellgemma_invert.report import write_protocol
from cellgemma_invert.search import ScreenConfig, screen
from cellgemma_invert.types import Baseline, Perturbation

from .mocks import synthetic_baseline, synthetic_effects
from .store import Store

ALLOWED_DATASETS = (
    "tahoe", "l1000", "sciplex", "emeraldbay",
    "k562", "replogle", "vcc", "norman",
    "parse", "dong", "tisch",
)


class Worker(threading.Thread):
    def __init__(self, store: Store, runs_dir: Path, poll_seconds: float = 0.2) -> None:
        super().__init__(daemon=True, name="screen-worker")
        self.store = store
        self.runs_dir = Path(runs_dir)
        self.poll_seconds = poll_seconds
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        while not self._stop.is_set():
            rows = self.store.queued()
            if not rows:
                self._stop.wait(self.poll_seconds)
                continue
            self._run_job(rows[0])

    # ------------------------------------------------------------------ job

    def _run_job(self, row: dict[str, Any]) -> None:
        screen_id = row["id"]
        run_dir = self.runs_dir / screen_id
        run_dir.mkdir(parents=True, exist_ok=True)
        self.store.update(screen_id, status="running", phase="starting", done=0, error=None)

        try:
            candidates = [Perturbation(**entry) for entry in row["candidates"]]
            scorer, baseline = self._build(row, candidates)

            config = ScreenConfig(
                target=row["target"],
                direction=row["direction"],
                samples=1 if row["scorer"] == "mock" else 3,
                cache=run_dir / "scores.jsonl",
            )

            def progress(phase: str, done: int, total: int) -> None:
                self.store.update(screen_id, phase=phase, done=done, total=total)

            results = screen(scorer, baseline, candidates, config, progress=progress)

            write_csv(run_dir / "ranked.csv", results)
            write_protocol(
                run_dir / "protocol.md",
                results,
                target=row["target"],
                direction=row["direction"],
                dataset=row["dataset"],
                top=25,
            )
            (run_dir / "results.json").write_text(
                json.dumps([_result_row(r) for r in results], indent=2), encoding="utf-8"
            )
            self.store.update(
                screen_id,
                status="done",
                phase="done",
                done=len(results),
                total=len(results),
            )
        except Exception as err:  # noqa: BLE001 - surface it in the UI, keep serving
            (run_dir / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
            self.store.update(
                screen_id, status="error", error=f"{type(err).__name__}: {err}"[:500]
            )

    def _build(self, row: dict[str, Any], candidates: list[Perturbation]):
        if row["scorer"] == "mock":
            effects = synthetic_effects(candidates, row["target"])
            from cellgemma_invert.scorers import MockScorer

            return MockScorer(effects), synthetic_baseline(effects, row["target"])

        from cellgemma_invert.cellgemma_scorer import CellGemmaScorer

        return CellGemmaScorer(row["dataset"]), _real_baseline(row["dataset"])


def _real_baseline(dataset: str) -> Baseline:
    import json as _json
    from pathlib import Path as _Path

    from huggingface_hub import hf_hub_download

    from cellgemma_invert.cellgemma_scorer import MODEL_ID

    path = hf_hub_download(MODEL_ID, "controls_sample.json")
    controls = _json.loads(_Path(path).read_text(encoding="utf-8"))
    return Baseline.from_controls(controls, dataset, 0)


def _result_row(result) -> dict[str, Any]:
    p = result.perturbation
    return {
        "id": p.id,
        "name": p.name,
        "kind": p.kind,
        "score": round(result.score, 4),
        "stability": round(result.stability, 3),
        "effect": None if result.effect is None else round(result.effect, 4),
        "smiles": p.smiles,
        "concentration_uM": p.concentration_uM,
    }
