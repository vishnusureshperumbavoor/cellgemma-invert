# Predicted up-regulators of HSPA5

Model: CellGemma (`google/cellgemma-e4b`), decoder: `tahoe`. Candidates ranked: 4.

> Research use only. These are statistical predictions from high-throughput screens, not findings. Validate every candidate in the lab, and compare against the mean-shift baseline rather than reading scores as absolutes.

| # | Candidate | Kind | Score | Stability | Effect (LFC) | Dose |
|---|---|---|---|---|---|---|
| 1 | Panobinostat | drug | +0.296 | 100% | +0.296 | 0.5 uM |
| 2 | Imatinib | drug | -0.034 | 0% | -0.034 | 1 uM |
| 3 | Metformin | drug | -0.038 | 0% | -0.038 | 10 uM |
| 4 | Vorinostat | drug | -0.038 | 0% | -0.038 | 1 uM |

Score: mean predicted log fold change of HSPA5 across samples (decoder mode) or a positional rank score (no decoder).
Stability: fraction of samples in which the gene moved in the requested direction. Low stability means the candidate is a coin flip.
