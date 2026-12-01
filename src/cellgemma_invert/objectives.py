"""What "better" means for a screen.

An objective turns a prediction into a scalar. Two scoring modes exist because
the model has two output regimes:

* ``decoder`` - a dataset-matched ExpressionDecoder turned the gene list into log
  fold changes, so the score is a magnitude in LFC space.
* ``rank``    - no decoder, only an ordered ``+GENE`` / ``-GENE`` list, so the
  score is positional. Genes listed earlier are predicted to move further.

The unit of a ``decoder`` score is LFC, the unit of a ``rank`` score is
dimensionless in (0, 1]. Never mix them in one leaderboard: print the mode.
"""

from __future__ import annotations

from dataclasses import dataclass

from .types import Direction, Prediction, ScoreMode


@dataclass(frozen=True)
class Objective:
    gene: str
    direction: Direction = "up"

    @property
    def symbol(self) -> str:
        return self.gene.upper()

    def score(self, prediction: Prediction, mode: ScoreMode = "decoder") -> float:
        raw = self._signed_effect(prediction, mode)
        return raw if self.direction == "up" else -raw

    def _signed_effect(self, prediction: Prediction, mode: ScoreMode) -> float:
        if mode == "decoder" and prediction.lfc is not None:
            value = prediction.lfc.get(self.symbol)
            if value is None:
                # The gene did not move relative to the mean shift, so its total
                # effect *is* the mean shift. Zero when no decoder was used.
                value = (prediction.mean_shift or {}).get(self.symbol, 0.0)
            return float(value)
        return _rank_score(prediction, self.symbol)

    def hit(self, prediction: Prediction) -> bool:
        return prediction.moved(self.symbol, self.direction)


def _rank_score(prediction: Prediction, gene: str) -> float:
    """Positional score: +1 for the first upregulated gene, negative for down.

    Appearing in the *opposite* list is evidence against the objective, not
    absence of evidence, so it earns a negative score.
    """
    if gene in prediction.up:
        i = prediction.up.index(gene)
        return 1.0 - i / max(len(prediction.up), 1)
    if gene in prediction.down:
        i = prediction.down.index(gene)
        return -(1.0 - i / max(len(prediction.down), 1))
    return 0.0
