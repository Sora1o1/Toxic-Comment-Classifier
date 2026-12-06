"""
Model explainability using SHAP and LIME.
Provides insights into why the model makes specific predictions.
"""

import importlib
import importlib.util
import logging
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class ModelExplainer:
    """
    Explainability wrapper for toxic comment classifiers.
    Supports both SHAP and LIME explanations.
    """
    
    def __init__(
        self,
        model,
        label_names: List[str],
        method: str = "lime",
    ):
        """
        Initialize explainer.
        
        Args:
            model: Trained model with predict_proba method
            label_names: Names of classification labels
            method: Explanation method - "lime" or "shap"
        """
        self.model = model
        self.label_names = label_names
        self.method = method
        self.num_labels = len(label_names)
        
        if method == "lime":
            try:
                lime_text = importlib.import_module("lime.lime_text")
            except ImportError as exc:
                raise ImportError(
                    "LIME explanations require the `lime` package. "
                    "Install it via `pip install lime`."
                ) from exc
            self.explainer = lime_text.LimeTextExplainer(
                class_names=label_names,
                bow=False,
            )
        elif method == "shap":
            if importlib.util.find_spec("shap") is None:
                raise ImportError(
                    "SHAP explanations require the `shap` package. "
                    "Install it via `pip install shap`."
                )
            # SHAP explainer will be initialized on-demand
            self.explainer = None
        else:
            raise ValueError(f"Unknown method: {method}. Choose 'lime' or 'shap'")
        
        logger.info(f"ModelExplainer initialized with method: {method}")
    
    def explain_prediction(
        self,
        text: str,
        num_features: int = 10,
        num_samples: int = 1000,
    ) -> Dict:
        """
        Explain prediction for a single text.
        
        Args:
            text: Input text to explain
            num_features: Number of features to show in explanation
            num_samples: Number of samples for LIME/SHAP
            
        Returns:
            Dictionary with explanations for each label
        """
        if self.method == "lime":
            return self._explain_with_lime(text, num_features, num_samples)
        elif self.method == "shap":
            return self._explain_with_shap(text, num_features, num_samples)
    
    def _explain_with_lime(
        self,
        text: str,
        num_features: int,
        num_samples: int,
    ) -> Dict:
        """Generate LIME explanations."""
        logger.info("Generating LIME explanation...")
        
        # Create prediction function for LIME
        def predict_fn(texts):
            return self.model.predict_proba(texts.tolist())
        
        # Get explanation
        explanation = self.explainer.explain_instance(
            text,
            predict_fn,
            num_features=num_features,
            num_samples=num_samples,
            labels=range(self.num_labels),
        )
        
        # Extract explanations for each label
        explanations = {}
        predictions = self.model.predict_proba([text])[0]
        
        for idx, label in enumerate(self.label_names):
            # Get feature weights
            features = explanation.as_list(label=idx)
            
            explanations[label] = {
                'prediction': float(predictions[idx]),
                'predicted_class': int(predictions[idx] >= 0.5),
                'features': features,
                'explanation_text': self._format_explanation(features, predictions[idx]),
            }
        
        return explanations
    
    def _explain_with_shap(
        self,
        text: str,
        num_features: int,
        num_samples: int,
    ) -> Dict:
        """Generate SHAP explanations."""
        logger.info("Generating SHAP explanation...")
        
        # Note: SHAP for text requires background data
        # This is a simplified implementation
        logger.warning("SHAP explanation for text is experimental")
        
        # Get prediction
        predictions = self.model.predict_proba([text])[0]
        
        # For now, return basic explanation
        # In practice, you'd use shap.Explainer with proper masker
        explanations = {}
        for idx, label in enumerate(self.label_names):
            explanations[label] = {
                'prediction': float(predictions[idx]),
                'predicted_class': int(predictions[idx] >= 0.5),
                'explanation_text': f"Prediction: {predictions[idx]:.4f}",
            }
        
        return explanations
    
    def _format_explanation(self, features: List[tuple], prediction: float) -> str:
        """Format feature explanations as readable text."""
        lines = [f"Prediction Score: {prediction:.4f}\n"]
        lines.append("Top Contributing Features:")
        
        for feature, weight in features:
            direction = "→ increases" if weight > 0 else "→ decreases"
            lines.append(f"  '{feature}' {direction} toxicity (weight: {weight:.4f})")
        
        return "\n".join(lines)
    
    def visualize_explanation(
        self,
        text: str,
        label: str,
        num_features: int = 10,
        save_path: Optional[str] = None,
    ) -> None:
        """
        Visualize explanation for a specific label.
        
        Args:
            text: Input text
            label: Label to explain
            num_features: Number of features to show
            save_path: Path to save figure (optional)
        """
        if label not in self.label_names:
            raise ValueError(f"Unknown label: {label}")
        
        explanations = self.explain_prediction(text, num_features=num_features)
        label_explanation = explanations[label]
        
        if 'features' not in label_explanation:
            logger.warning("No features available for visualization")
            return
        
        features = label_explanation['features']
        
        # Prepare data for plotting
        feature_names = [f[0] for f in features]
        weights = [f[1] for f in features]
        
        # Create horizontal bar chart
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 6))
        
        colors = ['green' if w > 0 else 'red' for w in weights]
        y_pos = np.arange(len(feature_names))
        
        ax.barh(y_pos, weights, color=colors, alpha=0.6)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(feature_names)
        ax.set_xlabel('Feature Weight')
        ax.set_title(f'LIME Explanation for "{label}"\nPrediction: {label_explanation["prediction"]:.4f}')
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        ax.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Explanation visualization saved to {save_path}")
        
        plt.show()
    
    def explain_batch(
        self,
        texts: List[str],
        num_features: int = 10,
    ) -> List[Dict]:
        """
        Explain predictions for multiple texts.
        
        Args:
            texts: List of input texts
            num_features: Number of features per explanation
            
        Returns:
            List of explanation dictionaries
        """
        logger.info(f"Generating explanations for {len(texts)} texts...")
        
        explanations = []
        for text in texts:
            try:
                exp = self.explain_prediction(text, num_features=num_features)
                explanations.append(exp)
            except Exception as e:
                logger.error(f"Error explaining text: {e}")
                explanations.append({})
        
        return explanations


def explain_prediction(
    model,
    text: str,
    label_names: List[str],
    method: str = "lime",
    num_features: int = 10,
    visualize: bool = False,
    save_path: Optional[str] = None,
) -> Dict:
    """
    Convenience function to explain a single prediction.
    
    Args:
        model: Trained model
        text: Input text
        label_names: Names of labels
        method: Explanation method
        num_features: Number of features to show
        visualize: Whether to create visualization
        save_path: Path to save visualization
        
    Returns:
        Dictionary with explanations
    """
    explainer = ModelExplainer(model, label_names, method=method)
    explanations = explainer.explain_prediction(text, num_features=num_features)
    
    if visualize:
        # Visualize for the label with highest prediction
        predictions = {label: exp['prediction'] for label, exp in explanations.items()}
        top_label = max(predictions, key=predictions.get)
        explainer.visualize_explanation(text, top_label, num_features, save_path)
    
    return explanations


def analyze_misclassifications(
    model,
    texts: List[str],
    true_labels: np.ndarray,
    label_names: List[str],
    num_samples: int = 5,
    method: str = "lime",
) -> List[Dict]:
    """
    Analyze misclassified samples to understand model failures.
    
    Args:
        model: Trained model
        texts: Input texts
        true_labels: Ground truth labels
        label_names: Names of labels
        num_samples: Number of misclassifications to analyze per label
        method: Explanation method
        
    Returns:
        List of analyzed misclassifications
    """
    logger.info("Analyzing misclassifications...")
    
    # Get predictions
    pred_proba = model.predict_proba(texts)
    pred_labels = (pred_proba >= 0.5).astype(int)
    
    # Find misclassifications
    misclassified = []
    
    for label_idx, label_name in enumerate(label_names):
        # Find samples where prediction doesn't match truth
        incorrect_mask = pred_labels[:, label_idx] != true_labels[:, label_idx]
        incorrect_indices = np.where(incorrect_mask)[0]
        
        if len(incorrect_indices) == 0:
            continue
        
        # Sample some misclassifications
        sample_size = min(num_samples, len(incorrect_indices))
        sampled_indices = np.random.choice(incorrect_indices, sample_size, replace=False)
        
        # Explain each
        explainer = ModelExplainer(model, label_names, method=method)
        
        for idx in sampled_indices:
            text = texts[idx]
            true_val = true_labels[idx, label_idx]
            pred_val = pred_labels[idx, label_idx]
            
            explanation = explainer.explain_prediction(text, num_features=5)
            
            misclassified.append({
                'label': label_name,
                'text': text[:200] + "..." if len(text) > 200 else text,
                'true_value': int(true_val),
                'predicted_value': int(pred_val),
                'prediction_score': float(pred_proba[idx, label_idx]),
                'explanation': explanation[label_name],
            })
    
    logger.info(f"Analyzed {len(misclassified)} misclassifications")
    return misclassified
