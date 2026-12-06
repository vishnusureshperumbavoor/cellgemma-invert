"""Deterministic fake biology, for demoing the app without a GPU.

Every number this produces is invented. The UI shows a banner saying so, and the
`data_source` field travels with the job so a screenshot cannot be mistaken for
a result.
"""

from __future__ import annotations

import hashlib

from cellgemma_invert.types import Baseline, Perturbation

# A small, recognisable gene set so the demo output looks like biology rather
# than random strings. Nothing here implies a real prediction.
GENES = [
    "HSPA5", "HSP90AA1", "HSP90B1", "CALR", "HSPA8",
    "GPNMB", "MITF", "TYR", "PMEL", "DCT",
    "HBZ", "HBG1", "HBG2", "HBA1", "ALAS2", "GYPB", "BLVRB", "SLC25A37",
    "MYC", "GATA1", "KLF1", "TSC22D1", "VIM", "RPL12", "EEF2",
    "EGFR", "MET", "AKT1", "MTOR", "TP53",
]


def synthetic_effects(
    perturbations: list[Perturbation], target: str, seed: int = 7
) -> dict[str, dict[str, float]]:
    """Hash every candidate into a few plausible-looking gene effects."""
    effects: dict[str, dict[str, float]] = {}
    target = target.upper()
    for perturbation in perturbations:
        digest = hashlib.sha256(f"{seed}:{perturbation.id}".encode()).digest()
        per_gene: dict[str, float] = {}
        count = 3 + digest[0] % 5
        for i in range(count):
            gene = GENES[digest[1 + i] % len(GENES)]
            magnitude = (digest[10 + i] % 200 - 100) / 50.0
            per_gene[gene] = round(magnitude, 3)
        # Roughly one candidate in four is a hit on the target, so a demo screen
        # has a spread of scores instead of a flat table.
        if digest[20] % 4 == 0:
            per_gene[target] = round(0.4 + (digest[21] % 160) / 100.0, 3)
        effects[perturbation.id] = per_gene
    return effects


def synthetic_baseline(effects: dict[str, dict[str, float]], target: str) -> Baseline:
    genes = sorted({g for per_gene in effects.values() for g in per_gene} | {target.upper()})
    return Baseline(dataset="mock", genes=genes or [target.upper()], control=[1.0] * len(genes))
