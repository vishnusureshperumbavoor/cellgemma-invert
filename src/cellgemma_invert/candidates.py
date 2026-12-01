"""Candidate loading and result tables."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

from .search import Result
from .types import Perturbation


def load_candidates(path: Path | str) -> list[Perturbation]:
    """Read candidates from CSV or JSON.

    CSV columns: id, kind, name, smiles, concentration_uM, kg_sentence.
    Only `id` is required; `kind` defaults to `drug`.
    """
    path = Path(path)
    if path.suffix.lower() == ".json":
        import json

        rows = json.loads(path.read_text(encoding="utf-8"))
    else:
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))

    seen: set[str] = set()
    out: list[Perturbation] = []
    for raw in rows:
        fields = {k: (v or "").strip() or None for k, v in raw.items() if k}
        pid = fields.get("id")
        if not pid:
            raise ValueError(f"{path}: row without an id: {fields}")
        if pid in seen:
            raise ValueError(f"{path}: duplicate id {pid!r}")
        seen.add(pid)
        concentration = fields.get("concentration_uM")
        out.append(
            Perturbation(
                id=pid,
                kind=(fields.get("kind") or "drug"),  # type: ignore[arg-type]
                name=fields.get("name") or pid,
                smiles=fields.get("smiles"),
                concentration_uM=None if concentration is None else float(concentration),
                kg_sentence=fields.get("kg_sentence"),
            )
        )
    return out


def write_csv(path: Path | str, results: Sequence[Result]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "rank", "id", "name", "kind", "score", "stability",
                "effect", "smiles", "concentration_uM", "phase",
            ]
        )
        for rank, result in enumerate(results, start=1):
            p = result.perturbation
            writer.writerow(
                [
                    rank, p.id, p.name, p.kind,
                    f"{result.score:.4f}",
                    f"{result.stability:.2f}",
                    "" if result.effect is None else f"{result.effect:.4f}",
                    p.smiles or "",
                    "" if p.concentration_uM is None else f"{p.concentration_uM:g}",
                    result.phase,
                ]
            )
    return path
