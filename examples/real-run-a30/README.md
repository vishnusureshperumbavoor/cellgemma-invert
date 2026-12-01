# Real run: A30, 2026-12-01

First execution of the CellGemma path. Not a mock.

- GPU: NVIDIA A30 (24 GB), JarvisLabs IN2
- Model: `google/cellgemma-e4b`, bf16, decoder `tahoe`, control cell `tahoe[0]`
- Command: `python -m cellgemma_invert.cli screen --scorer cellgemma --dataset tahoe --target HSPA5 --candidates examples/compounds.csv --samples 1 --keep-fraction 1.0 --min-keep 4`
- Wall clock: 635 s for 4 candidates (coarse 256 + fine 8192 each)

## What it shows

Panobinostat ranks first for HSPA5 at +0.296 LFC. That is consistent with the
independent single-perturbation run, where HSPA5 was the **top upregulated gene**
for Panobinostat, and with the known biology: HSPA5/HSP90AA1/HSP90B1 are the
heat-shock chaperone programme induced by HDAC inhibitors.

Vorinostat is the interesting miss: also an HDAC inhibitor, but it did not move
HSPA5 here. Either the model separates the two compounds (Panobinostat is the
more potent pan-HDAC inhibitor) or this is model noise. One seed, one sample,
four drugs — this is a demonstration of the pipeline, not evidence about either
compound.

Imatinib and Metformin sit at the mean shift (~-0.04), i.e. the model predicted
no HSPA5-specific response.

## Why this is here

The `examples/mock_effects.json` numbers (Panobinostat +1.82 on GPNMB) are
fabricated. In the real model, Panobinostat does **not** move GPNMB: it is
absent from the residual gene list and the score falls back to the mean shift
(+0.0004). Only numbers in this folder came from the model.
