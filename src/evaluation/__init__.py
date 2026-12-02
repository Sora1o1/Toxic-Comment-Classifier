"""Evaluation module for model performance assessment."""

from .metrics import MetricsCalculator, evaluate_model, compare_models
from .visualizations import plot_confusion_matrix, plot_roc_curves, plot_training_history

__all__ = [
    "MetricsCalculator",
    "evaluate_model",
    "compare_models",
    "plot_confusion_matrix",
    "plot_roc_curves",
    "plot_training_history",
]
