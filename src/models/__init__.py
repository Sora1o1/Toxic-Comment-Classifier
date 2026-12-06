"""Models module for toxic comment classification."""

from .baseline_model import BaselineClassifier
from .ensemble_model import EnsembleClassifier, create_ensemble

__all__ = [
    "TransformerClassifier",
    "BaselineClassifier",
    "EnsembleClassifier",
    "create_ensemble",
]


def __getattr__(name: str):
    """Lazily import TransformerClassifier so baseline usage does not require torch."""
    if name == "TransformerClassifier":
        try:
            from .transformer_model import TransformerClassifier
        except ImportError as exc:
            raise ImportError(
                "TransformerClassifier requires PyTorch and transformers. "
                "Install them via `pip install torch transformers`."
            ) from exc
        return TransformerClassifier
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
