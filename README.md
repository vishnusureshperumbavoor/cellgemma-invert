# cellgemma-invert

Point CellGemma backwards: give it a gene you want to move, get back a ranked list of perturbations predicted to move it.

CellGemma answers *"what does this drug do to this cell?"*. Almost every real question runs the other way — *"which of these 15,000 compounds raises GPNMB?"*, *"which of 20,000 knockdowns restores this pathway?"* The published workflow answered that by brute force: over a million forward simulations, then a wet-lab shortlist. This package is the missing direction as a reusable tool: two-phase search, resumable cache, batching, and an output a biologist can read.

## Quickstart

```bash
pip install -e .                 # search layer: stdlib only
pip install -e '.[model]'        # + torch/transformers for the real scorer

# what will this cost before spending GPU time?
cellgemma-invert plan --candidates examples/compounds.csv

# end-to-end with a deterministic mock, no GPU, no weights
cellgemma-invert screen --scorer mock \
  --mock-effects examples/mock_effects.json \
  --target GPNMB --candidates examples/compounds.csv --out runs/demo

# the real thing (needs a GPU; ~16 GB of weights)
cellgemma-invert screen --dataset tahoe \
  --target GPNMB --candidates examples/compounds.csv --out runs/gpnmb
```

Outputs in `--out`:

| File | What it is |
|---|---|
| `ranked.csv` | rank, id, name, score, stability, effect, dose, phase |
| `protocol.md` | top-N shortlist with the caveats attached, ready to forward |
| `scores.jsonl` | append-only cache; resume a killed run by re-running the same command |
| `errors.jsonl` | only if some candidates failed; the rest still completed |

## How it works

```
                 ┌── phase 1: coarse ─────────────┐   ┌── phase 2: fine ──────────┐
35k candidates → │ 256 tokens, 1 sample per cell │ → │ top 5%: 8192 tokens       │ → ranked
                 │ cheap enough to run on all     │   │ x 3 samples, full budget  │
                 └────────────────────────────────┘   └───────────────────────────┘
```

- **Scorer** owns everything expensive and model-specific (tokenise, generate, parse, decode). It returns *per-sample* predictions.
- **Search** owns the objective, aggregation, pruning, caching and failure isolation.
- **Objective** turns a prediction into a scalar: either a log fold change (decoder mode) or a positional rank score (no decoder).
- **Cache** is keyed by `(target, direction, candidate, phase)`, so screening GPNMB and then MYC in the same directory does not cross-contaminate.

### Two scoring modes, not interchangeable

| Mode | Needs | Score means | Use when |
|---|---|---|---|
| `decoder` | a dataset-matched `ExpressionDecoder` | log fold change of the target | your assay matches `tahoe` / `l1000` / `k562` / … |
| `rank` | nothing | +1 for the top upregulated gene, negative for the opposite list, 0 if absent | your assay has no decoder |

A `decoder` score of `1.8` and a `rank` score of `0.9` are not comparable. The protocol file records which one produced it.

### Why coarse-then-fine instead of a smarter search

Beam search over gene lists sounds better than it is: the objective is defined on a *single* gene, so the useful signal is already one scalar per candidate and pruning by it is close to optimal. The expensive part is not deciding what to try next — it is that phase 2 at 8k tokens costs ~30x phase 1 at 256. So: spend little on everything, then spend a lot on the survivors.

The failure mode is honest and worth stating: a candidate whose true effect only shows up beyond the first 256 generated genes can be pruned. `--keep-fraction` is the dial. Pruning is also *recorded* — cached coarse scores are reused on resume, so a rerun never silently changes the survivor set.

### Prompt construction

Prompts follow the model card exactly — same preamble wording, same section order (`preamble → perturbation → Source: → Mean Global prediction: → Target:`), same field formats per perturbation type. Deviating from this template is the most common way to get quietly worse predictions.

One consequence: because the variable part (the perturbation) sits *before* the long shared suffix, KV prefix caching cannot be used without reordering the template the model was trained on. Batching is the lever, not caching.

## Cost (measured, not guessed)

Measured on an **A30 (24 GB), 2026-12-01**, `google/cellgemma-e4b` in bf16:

| Measurement | Result |
|---|---|
| One 8,192-token sample, single sequence | **78 s** (~105 tok/s) |
| Four candidates (coarse 256 + fine 8,192 each) | **635 s**, 159 s/candidate |
| Batching 4 vs serial | **worse** — the 24 GB card is bandwidth-bound, so batching cost more per candidate than running one at a time |

So the honest extrapolation for 35,000 candidates, 5% kept, 3 samples:

```
coarse  26.3h
fine   114.2h
total  140.4h      (one A30, 8k-token fine phase)
```

That is ~6 days, not the 2 hours an earlier version of this file claimed. The
model was right; the throughput assumption was wrong by ~20x. `plan` now uses
the measured 105 tok/s default, and `--decode-tps` exists so you can put in your
own number after timing one batch.

What this changes in practice:

- **Prune harder.** `--keep-fraction 0.002` (70 survivors) turns the fine phase into ~5 h. The coarse phase is the cost centre, not the fine phase, which inverts the usual intuition.
- **Batch size 1 on a 24 GB card.** Batching only pays on hardware with spare bandwidth (A100/H100).
- **vLLM with continuous batching is the real fix**, not a bigger `--batch-size`. The `Scorer` protocol is the seam for it.

## Serving: vLLM / any OpenAI-compatible server

Batching inside `transformers` was slower per candidate than running one at a
time on a 24 GB A30, so the fix is continuous batching, not a bigger
`--batch-size`. `HttpScorer` speaks the OpenAI `/v1/completions` protocol, which
vLLM, SGLang, TGI and LM Studio all implement:

```bash
# on the GPU box
vllm serve google/cellgemma-e4b --max-model-len 16384 --port 8000

# on your laptop
cellgemma-invert screen --scorer http --base-url http://gpu:8000 \
  --dataset tahoe --target GPNMB --candidates drugs.csv --out runs/gpnmb
```

The client is stdlib `urllib`, so the laptop needs no torch. Pass `--no-decoder`
for rank-only scoring; pass `--dataset` to reconstruct LFCs locally with the
small decoder MLP.

Status: the client is tested against a protocol stub (9 tests), **not** against a
live vLLM server — vLLM support for this architecture is unverified, and a fair
throughput comparison needs an A100 or H100, not a 24 GB A30.

## Python API

```python
from cellgemma_invert import Baseline, ScreenConfig, screen

results = screen(
    scorer,                     # anything matching the Scorer protocol
    baseline,                   # Baseline(dataset, genes, control)
    [p for p in candidates],    # Perturbation(kind=..., ...)
    ScreenConfig(target="GPNMB", direction="up", cache="runs/scores.jsonl"),
)
for r in results[:10]:
    print(r.perturbation.name, r.score, r.stability)
```

Writing a scorer is ~20 lines; see `scorers.MockScorer` for the contract. `score_batch` returns one `PredictionSet` per perturbation, holding one `Prediction` per sample.

## Status

**Ran on a real GPU.** First execution of the CellGemma path was on 2026-12-01,
A30 24 GB, and the artifacts are in [`examples/real-run-a30/`](examples/real-run-a30/).

Two checks, neither of which the mock could have produced:

- **Panobinostat (HDAC inhibitor) on `tahoe`** → top upregulated genes were HSPA5, HSP90B1, HSP90AA1, CALR, HSPA8. That is the heat-shock/chaperone programme, the documented class effect of HDAC inhibition.
- **MYC knockdown in K562** → HBG1, HBG2, HBZ, HBA1, ALAS2, GYPB, SLC25A37, BLVRB. That is the erythroid differentiation programme, a well-documented consequence of MYC loss in K562.

The second one is the stronger evidence: it is specific, non-obvious, and not
something a broken parser would produce. A parser bug produces noise, not
haemoglobin.

Two things the first run exposed:

- `device_map=None` silently loaded 16 GB of weights onto the CPU. Fixed: the scorer now raises if the weights do not land on a CUDA device.
- The model repeats a gene occasionally (`+BLVRB` twice in one list), which would double-score it in the decoder. Fixed: parse dedupes while preserving rank.

Still unvalidated: prediction quality against the published benchmarks.

### Stability across seeds (3 samples, MYC knockdown in K562)

The *signature* is stable; the *gene list* is not.

| Sample | up / down | Top upregulated |
|---|---|---|
| 1 | 648 / 197 | BLVRB HBZ TSC22D1 GYPB FAM210B SLC25A37 ALAS2 CSTB GSTP1 HBG2 |
| 2 | 620 / 170 | BLVRB ALAS2 SLC25A37 HBZ GYPB KLF1 LBH HBA1 UROD CRYM |
| 3 | 987 / 1114 | HBZ BLVRB GYPB ALAS2 SLC25A37 HBG2 HBG1 GSTP1 FAM83A CSTB |

`BLVRB`, `HBZ`, `GYPB`, `ALAS2` and `SLC25A37` appear in all three: the erythroid
differentiation programme is reproducible. But list lengths swing from 790 to
2,101 genes, and MYC itself appears in only 1 of 3 samples (33% stability). So a
single sample gives you the right *programme* and an unreliable *shortlist* —
which is exactly why `samples=3` and the `stability` column exist, and why a
score without its stability is not a result.

Throughput is also not stable: the same 8,192-token sample took 78 s on one A30
run and 225 s on another. Measure your own before trusting any plan output.

One further check was started and deliberately cut short: a 3-sample Panobinostat
run was still generating after 17 minutes, so it was killed rather than paid for.
Nothing in this repo depends on that result.

## Limitations

- Decoders do not transfer across assays. Bulking a single-cell decoder onto bulk data, or vice versa, gives plausible-looking nonsense.
- Scores are predictions from high-throughput screens. Research use only; every candidate needs wet-lab validation, and should be compared against the mean-shift baseline rather than read as an absolute effect.
- Sampling is `temperature=0.7` with no seed, matching the evaluated configuration — hence `stability` across samples. Low stability means the candidate is a coin flip, not a weak hit.

## Roadmap

- Multi-gene objectives (score a signature, not one gene): cosine to a desired LFC vector, or `up A and down B`.
- Prior filters before phase 1 (target class, pathway membership) to cut 35k to 3k.
- vLLM backend: the `Scorer` protocol is the seam — swap `generate` for a batched server call.
- Dose dimension: `Perturbation` already carries concentration; a `screen_doses` sweep would turn one point into a curve.

## Tests

```bash
python -m unittest discover -s tests -v      # 23 tests, no GPU, no network
```
