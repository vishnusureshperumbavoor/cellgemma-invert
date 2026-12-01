"""Prompt construction shared by every scorer.

Kept dependency-free (no numpy, no torch) so that an HTTP client on a laptop and
the GPU-side scorer build byte-identical prompts. Two implementations of this
template would drift, and drift here is silent: the model still answers, just
worse.
"""

from __future__ import annotations

from .types import Baseline

MODEL_ID = "google/cellgemma-e4b"

# Word-for-word from the model card. Do not paraphrase.
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

TOP_K_GENES = 1000


def top_genes_text(values: list[float], genes: list[str], k: int = TOP_K_GENES) -> str:
    """Top-k positively expressed genes, highest first, as one space-joined string."""
    order = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
    return " ".join([genes[i] for i in order if values[i] > 0][:k])


def prepare_baseline(baseline: Baseline, mean_deltas: dict[str, float] | None) -> dict:
    """Rank the control cell and the mean-shift baseline into prompt sections."""
    genes = [g.upper() for g in baseline.genes]
    control = [float(v) for v in baseline.control]
    if mean_deltas:
        mean_delta = [float(mean_deltas.get(g, 0.0)) for g in genes]
        mean_shift = {g: d for g, d in zip(genes, mean_delta)}
    else:
        mean_delta = [0.0] * len(genes)
        mean_shift = {}
    mean_expr = [max(0.0, c + d) for c, d in zip(control, mean_delta)]
    return {
        "genes": genes,
        "index": {g: i for i, g in enumerate(genes)},
        "control": control,
        "mean_expr": mean_expr,
        "mean_shift": mean_shift,
        "source": top_genes_text(control, genes),
        "mean_global": top_genes_text(mean_expr, genes),
    }


def build_prompt(perturbation_text: str, source: str, mean_global: str) -> str:
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {source}\n\n"
        f"Mean Global prediction: {mean_global}\n"
        "Target: "
    )


def wrap_turn(prompt: str) -> str:
    """Gemma 4 turn format. Tokenize with add_special_tokens=False."""
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def dedupe(genes: list[str]) -> list[str]:
    """Keep first occurrence: the model repeats a gene occasionally, and rank is
    part of the decoder's input, so a duplicate would be scored twice."""
    seen: set[str] = set()
    out: list[str] = []
    for gene in genes:
        if gene not in seen:
            seen.add(gene)
            out.append(gene)
    return out


def parse_gene_lists(text: str, index: dict[str, int]) -> tuple[list[str], list[str]]:
    """Split `+GENE` / `-GENE` output into known up and down lists, ranks intact."""
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]
    return dedupe([g for g in up if g in index]), dedupe([g for g in down if g in index])
