"""
Comprehensive metrics calculation for multi-label classification.
"""

import logging
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    hamming_loss,
    classification_report,
    multilabel_confusion_matrix,
)

logger = logging.getLogger(__name__)


class MetricsCalculator:
    """Calculate comprehensive metrics for multi-label classification."""
    
    def __init__(self, label_names: List[str]):
        """
        Initialize metrics calculator.
        
        Args:
            label_names: Names of the labels
        """
        self.label_names = label_names
        self.num_labels = len(label_names)
    
    def calculate_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: Optional[np.ndarray] = None,
    ) -> Dict:
        """
        Calculate comprehensive metrics.
        
        Args:
            y_true: Ground truth labels (n_samples, n_labels)
            y_pred: Predicted binary labels (n_samples, n_labels)
            y_pred_proba: Predicted probabilities (optional)
            
        Returns:
            Dictionary with calculated metrics
        """
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        if y_true.shape != y_pred.shape:
            raise ValueError(
                f"y_true shape {y_true.shape} does not match y_pred shape {y_pred.shape}"
            )
        if y_true.ndim != 2 or y_true.shape[1] != self.num_labels:
            raise ValueError(
                f"Expected shape (n_samples, {self.num_labels}), got {y_true.shape}"
            )
        if len(y_true) == 0:
            raise ValueError("Cannot calculate metrics on empty arrays")

        metrics = {}
        
        # Overall metrics
        metrics['hamming_loss'] = float(hamming_loss(y_true, y_pred))
        metrics['subset_accuracy'] = float(accuracy_score(y_true, y_pred))
        
        # Per-label metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=None, zero_division=0
        )
        
        metrics['per_label'] = {}
        for idx, label in enumerate(self.label_names):
            metrics['per_label'][label] = {
                'precision': float(precision[idx]),
                'recall': float(recall[idx]),
                'f1_score': float(f1[idx]),
                'support': int(support[idx]),
            }
            
            # Add ROC-AUC if probabilities provided
            if y_pred_proba is not None:
                try:
                    auc = roc_auc_score(y_true[:, idx], y_pred_proba[:, idx])
                    metrics['per_label'][label]['roc_auc'] = float(auc)
                except ValueError:
                    # Can happen if only one class present
                    metrics['per_label'][label]['roc_auc'] = None
        
        # Macro averages
        metrics['macro_precision'] = float(np.mean(precision))
        metrics['macro_recall'] = float(np.mean(recall))
        metrics['macro_f1'] = float(np.mean(f1))
        
        # Micro averages
        micro_precision, micro_recall, micro_f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average='micro', zero_division=0
        )
        metrics['micro_precision'] = float(micro_precision)
        metrics['micro_recall'] = float(micro_recall)
        metrics['micro_f1'] = float(micro_f1)
        
        # Weighted averages
        weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average='weighted', zero_division=0
        )
        metrics['weighted_precision'] = float(weighted_precision)
        metrics['weighted_recall'] = float(weighted_recall)
        metrics['weighted_f1'] = float(weighted_f1)
        
        # ROC-AUC (macro average)
        if y_pred_proba is not None:
            try:
                metrics['macro_roc_auc'] = float(
                    roc_auc_score(y_true, y_pred_proba, average='macro')
                )
                metrics['micro_roc_auc'] = float(
                    roc_auc_score(y_true, y_pred_proba, average='micro')
                )
            except ValueError:
                metrics['macro_roc_auc'] = None
                metrics['micro_roc_auc'] = None
        
        return metrics
    
    def get_confusion_matrices(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """
        Get confusion matrix for each label.
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            
        Returns:
            Dictionary mapping label names to confusion matrices
        """
        # Get multi-label confusion matrices
        cm_list = multilabel_confusion_matrix(y_true, y_pred)
        
        confusion_matrices = {}
        for idx, label in enumerate(self.label_names):
            confusion_matrices[label] = cm_list[idx]
        
        return confusion_matrices
    
    def print_report(self, metrics: Dict) -> None:
        """
        Print formatted metrics report.
        
        Args:
            metrics: Metrics dictionary from calculate_metrics
        """
        print("\n" + "=" * 80)
        print("CLASSIFICATION REPORT")
        print("=" * 80)
        
        # Overall metrics
        print("\nOverall Metrics:")
        print(f"  Subset Accuracy: {metrics['subset_accuracy']:.4f}")
        print(f"  Hamming Loss: {metrics['hamming_loss']:.4f}")
        
        # Macro averages
        print("\nMacro Averages:")
        print(f"  Precision: {metrics['macro_precision']:.4f}")
        print(f"  Recall: {metrics['macro_recall']:.4f}")
        print(f"  F1-Score: {metrics['macro_f1']:.4f}")
        if 'macro_roc_auc' in metrics and metrics['macro_roc_auc'] is not None:
            print(f"  ROC-AUC: {metrics['macro_roc_auc']:.4f}")
        
        # Micro averages
        print("\nMicro Averages:")
        print(f"  Precision: {metrics['micro_precision']:.4f}")
        print(f"  Recall: {metrics['micro_recall']:.4f}")
        print(f"  F1-Score: {metrics['micro_f1']:.4f}")
        if 'micro_roc_auc' in metrics and metrics['micro_roc_auc'] is not None:
            print(f"  ROC-AUC: {metrics['micro_roc_auc']:.4f}")
        
        # Per-label metrics
        print("\nPer-Label Metrics:")
        print(f"{'Label':<20} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'ROC-AUC':>10} {'Support':>10}")
        print("-" * 80)
        
        for label, label_metrics in metrics['per_label'].items():
            auc_str = f"{label_metrics.get('roc_auc', 0):.4f}" if label_metrics.get('roc_auc') is not None else "N/A"
            print(
                f"{label:<20} "
                f"{label_metrics['precision']:>10.4f} "
                f"{label_metrics['recall']:>10.4f} "
                f"{label_metrics['f1_score']:>10.4f} "
                f"{auc_str:>10} "
                f"{label_metrics['support']:>10}"
            )
        
        print("=" * 80 + "\n")


def evaluate_model(
    model,
    texts: List[str],
    labels: np.ndarray,
    label_names: List[str],
    threshold: float = 0.5,
    return_predictions: bool = False,
    **model_kwargs,
) -> Dict:
    """
    Evaluate a model on given data.
    
    Args:
        model: Trained model with predict and predict_proba methods
        texts: List of text strings
        labels: Ground truth labels
        label_names: Names of labels
        threshold: Classification threshold
        return_predictions: Whether to return predictions
        **model_kwargs: Additional arguments for model prediction
        
    Returns:
        Dictionary with metrics (and predictions if requested)
    """
    logger.info("Evaluating model...")
    
    # Get predictions
    y_pred_proba = model.predict_proba(texts, **model_kwargs)
    y_pred = (y_pred_proba >= threshold).astype(int)
    
    # Calculate metrics
    calculator = MetricsCalculator(label_names)
    metrics = calculator.calculate_metrics(labels, y_pred, y_pred_proba)
    
    # Print report
    calculator.print_report(metrics)
    
    if return_predictions:
        metrics['predictions'] = {
            'probabilities': y_pred_proba,
            'binary': y_pred,
        }
    
    return metrics


def compare_models(
    models: Dict,
    texts: List[str],
    labels: np.ndarray,
    label_names: List[str],
    threshold: float = 0.5,
) -> Dict:
    """
    Compare multiple models on the same data.
    
    Args:
        models: Dictionary mapping model names to model objects
        texts: List of text strings
        labels: Ground truth labels
        label_names: Names of labels
        threshold: Classification threshold
        
    Returns:
        Dictionary with comparison results
    """
    logger.info(f"Comparing {len(models)} models...")
    
    comparison = {}
    
    for model_name, model in models.items():
        logger.info(f"\nEvaluating {model_name}...")
        metrics = evaluate_model(
            model=model,
            texts=texts,
            labels=labels,
            label_names=label_names,
            threshold=threshold,
        )
        comparison[model_name] = metrics
    
    # Create summary comparison
    print("\n" + "=" * 100)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 100)
    print(f"{'Model':<20} {'Macro F1':>12} {'Micro F1':>12} {'Macro AUC':>12} {'Hamming Loss':>15}")
    print("-" * 100)
    
    for model_name, metrics in comparison.items():
        auc_str = f"{metrics.get('macro_roc_auc', 0):.4f}" if metrics.get('macro_roc_auc') is not None else "N/A"
        print(
            f"{model_name:<20} "
            f"{metrics['macro_f1']:>12.4f} "
            f"{metrics['micro_f1']:>12.4f} "
            f"{auc_str:>12} "
            f"{metrics['hamming_loss']:>15.4f}"
        )
    
    print("=" * 100 + "\n")
    
    return comparison
