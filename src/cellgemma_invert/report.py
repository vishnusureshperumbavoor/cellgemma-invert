"""The wet-lab-facing artifact.

A ranked table is a research input, not a finding. The protocol file says so out
loud, above the table, because the first thing that happens to a CSV is that
someone forwards it to a biologist who did not read the model card.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from .search import Result


def write_protocol(
    path: Path | str,
    results: Sequence[Result],
    *,
    target: str,
    direction: str,
    dataset: str,
    top: int = 25,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrow = "up" if direction == "up" else "down"
    lines = [
        f"# Predicted {arrow}-regulators of {target.upper()}",
        "",
        f"Model: CellGemma (`google/cellgemma-e4b`), decoder: `{dataset}`. "
        f"Candidates ranked: {len(results)}.",
        "",
        "> Research use only. These are statistical predictions from high-throughput "
        "screens, not findings. Validate every candidate in the lab, and compare "
        "against the mean-shift baseline rather than reading scores as absolutes.",
        "",
        "| # | Candidate | Kind | Score | Stability | Effect (LFC) | Dose |",
        "|---|---|---|---|---|---|---|",
    ]
    for rank, result in enumerate(results[:top], start=1):
        p = result.perturbation
        effect = "-" if result.effect is None else f"{result.effect:+.3f}"
        dose = "-" if p.concentration_uM is None else f"{p.concentration_uM:g} uM"
        lines.append(
            f"| {rank} | {p.name} | {p.kind} | {result.score:+.3f} | "
            f"{result.stability:.0%} | {effect} | {dose} |"
        )
    lines += [
        "",
        f"Score: mean predicted log fold change of {target.upper()} across samples "
        "(decoder mode) or a positional rank score (no decoder).",
        "Stability: fraction of samples in which the gene moved in the requested "
        "direction. Low stability means the candidate is a coin flip.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
