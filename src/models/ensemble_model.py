"""
Ensemble model combining multiple classifiers for improved performance.
Supports voting and stacking strategies.
"""

import logging
from pathlib import Path
from typing import List, Optional

import joblib
import numpy as np

logger = logging.getLogger(__name__)


class EnsembleClassifier:
    """
    Ensemble classifier that combines predictions from multiple models.
    Supports weighted voting and stacking strategies.
    """
    
    def __init__(
        self,
        models: List,
        model_names: List[str],
        weights: Optional[List[float]] = None,
        method: str = "voting",
    ):
        """
        Initialize ensemble classifier.
        
        Args:
            models: List of trained classifier objects
            model_names: Names of the models
            weights: Weights for each model (for voting method)
            method: Ensemble method - "voting" or "stacking"
        """
        if not models:
            raise ValueError("EnsembleClassifier requires at least one model")
        if len(model_names) != len(models):
            raise ValueError("Number of model_names must match number of models")
        if method not in ("voting", "stacking"):
            raise ValueError(f"Unknown ensemble method: {method}")

        self.models = models
        self.model_names = model_names
        self.method = method
        
        if weights is None:
            # Equal weights
            self.weights = [1.0 / len(models)] * len(models)
        else:
            if len(weights) != len(models):
                raise ValueError("Number of weights must match number of models")
            if any(w < 0 for w in weights):
                raise ValueError("Model weights must be non-negative")
            # Normalize weights
            total = sum(weights)
            if total <= 0:
                raise ValueError("Sum of model weights must be positive")
            self.weights = [w / total for w in weights]
        
        logger.info(f"Ensemble created with {len(models)} models using {method} method")
        logger.info(f"Model weights: {dict(zip(model_names, self.weights))}")
    
    def predict_proba(self, texts: List[str], **kwargs) -> np.ndarray:
        """
        Predict probabilities using ensemble method.
        
        Args:
            texts: List of text strings
            **kwargs: Additional arguments passed to individual models
            
        Returns:
            Array of shape (n_samples, n_labels) with ensemble probabilities
        """
        all_proba = []
        
        for model, name, weight in zip(self.models, self.model_names, self.weights):
            logger.info(f"Getting predictions from {name}...")
            
            # Get predictions from model
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(texts, **kwargs)
            else:
                raise ValueError(f"Model {name} does not have predict_proba method")
            
            all_proba.append(proba)
        
        if self.method == "voting":
            # Weighted average of probabilities
            ensemble_proba = np.zeros_like(all_proba[0])
            for proba, weight in zip(all_proba, self.weights):
                ensemble_proba += proba * weight
            
        elif self.method == "stacking":
            # Simple averaging (can be extended with a meta-learner)
            ensemble_proba = np.mean(all_proba, axis=0)
        
        else:
            raise ValueError(f"Unknown ensemble method: {self.method}")
        
        return ensemble_proba
    
    def predict(self, texts: List[str], threshold: float = 0.5, **kwargs) -> np.ndarray:
        """
        Predict binary labels using ensemble.
        
        Args:
            texts: List of text strings
            threshold: Classification threshold
            **kwargs: Additional arguments passed to predict_proba
            
        Returns:
            Array of shape (n_samples, n_labels) with binary predictions
        """
        proba = self.predict_proba(texts, **kwargs)
        return (proba >= threshold).astype(int)
    
    def get_individual_predictions(self, texts: List[str], **kwargs) -> dict:
        """
        Get predictions from each individual model.
        
        Args:
            texts: List of text strings
            **kwargs: Additional arguments passed to models
            
        Returns:
            Dictionary mapping model names to their predictions
        """
        predictions = {}
        
        for model, name in zip(self.models, self.model_names):
            proba = model.predict_proba(texts, **kwargs)
            predictions[name] = proba
        
        return predictions
    
    def save_model(self, path: str) -> None:
        """
        Save ensemble configuration (not the individual models).
        Individual models should be saved separately.
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        config = {
            'model_names': self.model_names,
            'weights': self.weights,
            'method': self.method,
        }
        
        joblib.dump(config, path / "ensemble_config.pkl")
        logger.info(f"Ensemble config saved to {path}")
    
    @classmethod
    def load_ensemble(
        cls,
        path: str,
        models: List,
    ) -> "EnsembleClassifier":
        """
        Load ensemble configuration and combine with provided models.
        
        Args:
            path: Path to ensemble config
            models: List of loaded model objects (in same order as saved)
            
        Returns:
            EnsembleClassifier instance
        """
        path = Path(path)
        config = joblib.load(path / "ensemble_config.pkl")

        if len(models) != len(config['model_names']):
            raise ValueError(
                f"Expected {len(config['model_names'])} models ({config['model_names']}), got {len(models)}"
            )
        
        return cls(
            models=models,
            model_names=config['model_names'],
            weights=config['weights'],
            method=config['method'],
        )


def create_ensemble(
    baseline_model,
    transformer_model,
    baseline_weight: float = 0.3,
    transformer_weight: float = 0.7,
    method: str = "voting",
) -> EnsembleClassifier:
    """
    Create an ensemble combining baseline and transformer models.
    
    Args:
        baseline_model: Trained baseline classifier
        transformer_model: Trained transformer classifier
        baseline_weight: Weight for baseline model
        transformer_weight: Weight for transformer model
        method: Ensemble method
        
    Returns:
        EnsembleClassifier instance
    """
    return EnsembleClassifier(
        models=[baseline_model, transformer_model],
        model_names=["baseline", "transformer"],
        weights=[baseline_weight, transformer_weight],
        method=method,
    )
