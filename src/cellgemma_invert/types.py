"""Core value types.

Deliberately dependency-free: the search layer must import on a host with no
torch, no GPU and no model weights. Only `cellgemma_scorer` pulls the stack in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Kind = Literal["drug", "crispr", "cytokine", "clinical"]
Direction = Literal["up", "down"]
ScoreMode = Literal["decoder", "rank"]


@dataclass(frozen=True)
class Perturbation:
    """One candidate intervention, rendered the way CellGemma saw it in training.

    Field formats come from the model card; deviating from them measurably
    degrades prediction quality, so rendering lives with the type.
    """

    id: str
    kind: Kind
    name: str
    smiles: str | None = None
    concentration_uM: float | None = None
    kg_sentence: str | None = None

    def prompt_text(self) -> str:
        if self.kind == "drug":
            if not self.smiles or self.concentration_uM is None:
                raise ValueError(f"{self.id}: drug needs smiles and concentration_uM")
            return (
                f"Drug name: {self.name}\n"
                f"Drug SMILES: {self.smiles}\n"
                f"Concentration: {self.concentration_uM:g} uM"
            )
        if self.kind == "crispr":
            if not self.kg_sentence:
                raise ValueError(f"{self.id}: crispr needs kg_sentence (from kg_sentences.json)")
            return f"Gene knockdown: {self.kg_sentence.strip()}"
        if self.kind == "cytokine":
            if not self.kg_sentence:
                raise ValueError(f"{self.id}: cytokine needs kg_sentence (from kg_sentences.json)")
            return f"{self.name} {self.kg_sentence.strip()}"
        if self.kind == "clinical":
            return self.name
        raise ValueError(f"{self.id}: unknown perturbation kind {self.kind!r}")


@dataclass(frozen=True)
class Baseline:
    """A cell's unperturbed state: log1p expression aligned to a gene list."""

    dataset: str
    genes: list[str]
    control: list[float]
    cell_idx: int = 0

    def __post_init__(self) -> None:
        if len(self.genes) != len(self.control):
            raise ValueError("genes and control must be the same length")

    @classmethod
    def from_controls(cls, controls_all: dict, dataset: str, cell_idx: int = 0) -> "Baseline":
        """Build from the model card's `controls_sample.json` layout."""
        entry = controls_all[dataset]
        genes = [g.upper() for g in entry["genes"]]
        expr = entry["cells"][cell_idx]["expression"]
        return cls(
            dataset=dataset,
            genes=genes,
            control=[float(v) for v in expr],
            cell_idx=cell_idx,
        )


@dataclass
class Prediction:
    """One sampled forward pass: ranked residual DEGs, plus continuous LFC if a
    matching ExpressionDecoder was available."""

    up: list[str] = field(default_factory=list)
    down: list[str] = field(default_factory=list)
    #: Sparse: only the genes the model predicted to move.
    lfc: dict[str, float] | None = None
    #: Dataset-wide mean shift, for genes that did not move. Supplied by the
    #: scorer so the objective can score any gene without a dense 20k-float dict.
    mean_shift: dict[str, float] | None = None
    #: Raw model output, kept for debugging and for the sanity check.
    raw: str = ""

    def moved(self, gene: str, direction: Direction) -> bool:
        target = self.up if direction == "up" else self.down
        return gene.upper() in target


@dataclass
class PredictionSet:
    """All samples drawn for one perturbation. Aggregation happens in the search
    layer, which is the only place that knows the objective."""

    samples: list[Prediction] = field(default_factory=list)
