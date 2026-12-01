"""Inverse search over CellGemma.

The model answers "what does this perturbation do to this cell?". Most real
questions run the other way: "what perturbation moves this gene?". This package
is the missing direction: a two-phase screen with caching, batching and a
wet-lab-ready shortlist.

    from cellgemma_invert import ScreenConfig, screen
"""

from .objectives import Objective
from .search import Result, ScreenConfig, load_results, screen
from .types import Baseline, Perturbation, Prediction, PredictionSet

__version__ = "0.1.0"

__all__ = [
    "Baseline",
    "Objective",
    "Perturbation",
    "Prediction",
    "PredictionSet",
    "Result",
    "ScreenConfig",
    "load_results",
    "screen",
]
