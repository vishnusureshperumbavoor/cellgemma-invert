"""One perturbation, real model. Run this before any screen.

`myc` is the control that matters: knocking down MYC must push MYC down. If it
does not, the prompt/parse/decoder port is wrong. `panobinostat` is a
drug-path check - an HDAC inhibitor should induce the heat-shock/chaperone
programme (HSPA5, HSP90AA1, HSP90B1, CALR), which is a class effect rather than
a claim about any single gene.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from huggingface_hub import hf_hub_download

from cellgemma_invert.cellgemma_scorer import MODEL_ID, CellGemmaScorer
from cellgemma_invert.types import Baseline, Perturbation

CHECKS = {
    "panobinostat": (
        "tahoe",
        "GPNMB",
        Perturbation(
            id="panobinostat",
            kind="drug",
            name="Panobinostat",
            smiles="Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
            concentration_uM=0.5,
        ),
    ),
    "myc": (
        "k562",
        "MYC",
        Perturbation(
            id="myc",
            kind="crispr",
            name="MYC",
            kg_sentence=(
                "MYC is a bHLH transcription factor that binds E-box sequences and "
                "drives cell cycle progression, ribosome biogenesis and metabolism."
            ),
        ),
    ),
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", choices=sorted(CHECKS), default="myc")
    parser.add_argument("--tokens", type=int, default=8192)
    parser.add_argument("--samples", type=int, default=1)
    args = parser.parse_args()

    dataset, target, perturbation = CHECKS[args.check]

    controls_path = hf_hub_download(MODEL_ID, "controls_sample.json")
    controls = json.loads(Path(controls_path).read_text(encoding="utf-8"))
    baseline = Baseline.from_controls(controls, dataset, 0)
    print(f"check={args.check} dataset={dataset} target={target} "
          f"genes={len(baseline.genes)}", flush=True)

    scorer = CellGemmaScorer(dataset)
    print(f"model on {scorer.device}, mode={scorer.mode}", flush=True)

    started = time.time()
    predictions = scorer.score_batch(
        baseline, [perturbation], max_new_tokens=args.tokens, samples=args.samples
    )[0]
    elapsed = time.time() - started
    print(f"generated {args.samples} sample(s) in {elapsed:.1f}s "
          f"({elapsed / args.samples:.1f}s per sample)", flush=True)

    for index, pred in enumerate(predictions.samples, start=1):
        print(f"\n--- sample {index} ---", flush=True)
        print("raw head:", pred.raw[:240].replace("\n", " | "), flush=True)
        print(f"parsed: up {len(pred.up)} / down {len(pred.down)}", flush=True)
        print("top up:  ", " ".join(pred.up[:12]), flush=True)
        print("top down:", " ".join(pred.down[:12]), flush=True)
        print(f"{target}: in_up={target in pred.up} in_down={target in pred.down}", flush=True)
        if pred.lfc is not None:
            print(
                f"{target}: LFC={pred.lfc.get(target)} "
                f"mean_shift={(pred.mean_shift or {}).get(target)}",
                flush=True,
            )
        else:
            print(f"{target}: rank mode (no decoder)", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
