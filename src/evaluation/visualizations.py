"""
Visualization utilities for model evaluation.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, auc

try:
    import seaborn as sns

    sns.set_style("whitegrid")
except ImportError:
    sns = None

logger = logging.getLogger(__name__)

plt.rcParams['figure.figsize'] = (12, 8)


def plot_confusion_matrix(
    confusion_matrices: Dict[str, np.ndarray],
    save_path: Optional[str] = None,
) -> None:
    """
    Plot confusion matrices for all labels.
    
    Args:
        confusion_matrices: Dict mapping label names to confusion matrices
        save_path: Path to save figure (optional)
    """
    num_labels = len(confusion_matrices)
    cols = 3
    rows = (num_labels + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    axes = axes.flatten() if num_labels > 1 else [axes]
    
    for idx, (label, cm) in enumerate(confusion_matrices.items()):
        ax = axes[idx]
        
        if sns is not None:
            sns.heatmap(
                cm,
                annot=True,
                fmt='d',
                cmap='Blues',
                ax=ax,
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'],
            )
        else:
            ax.imshow(cm, cmap='Blues')
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(['Negative', 'Positive'])
            ax.set_yticklabels(['Negative', 'Positive'])
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(j, i, str(int(cm[i, j])), ha='center', va='center')
        ax.set_title(f'{label}')
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')
    
    # Hide extra subplots
    for idx in range(num_labels, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Confusion matrices saved to {save_path}")
    
    plt.show()


def plot_roc_curves(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    label_names: List[str],
    save_path: Optional[str] = None,
) -> None:
    """
    Plot ROC curves for all labels.
    
    Args:
        y_true: Ground truth labels (n_samples, n_labels)
        y_pred_proba: Predicted probabilities
        label_names: Names of labels
        save_path: Path to save figure (optional)
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for idx, label in enumerate(label_names):
        ax = axes[idx]
        
        # Calculate ROC curve
        try:
            fpr, tpr, _ = roc_curve(y_true[:, idx], y_pred_proba[:, idx])
            roc_auc = auc(fpr, tpr)
            
            # Plot
            ax.plot(fpr, tpr, lw=2, label=f'AUC = {roc_auc:.3f}')
            ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random')
            ax.set_xlim([0.0, 1.0])
            ax.set_ylim([0.0, 1.05])
            ax.set_xlabel('False Positive Rate')
            ax.set_ylabel('True Positive Rate')
            ax.set_title(f'ROC Curve - {label}')
            ax.legend(loc="lower right")
            ax.grid(True)
        except ValueError:
            ax.text(0.5, 0.5, 'Insufficient data', ha='center', va='center')
            ax.set_title(f'ROC Curve - {label}')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"ROC curves saved to {save_path}")
    
    plt.show()


def plot_training_history(
    history: Dict,
    save_path: Optional[str] = None,
) -> None:
    """
    Plot training history (loss curves).
    
    Args:
        history: Dictionary with 'train_loss' and optionally 'val_loss'
        save_path: Path to save figure (optional)
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    ax.plot(epochs, history['train_loss'], 'b-', linewidth=2, label='Training Loss')
    
    if 'val_loss' in history and history['val_loss']:
        ax.plot(epochs, history['val_loss'], 'r-', linewidth=2, label='Validation Loss')
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Training History', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Training history saved to {save_path}")
    
    plt.show()


def plot_model_comparison(
    comparison: Dict,
    metric: str = 'macro_f1',
    save_path: Optional[str] = None,
) -> None:
    """
    Plot comparison of multiple models on a specific metric.
    
    Args:
        comparison: Dictionary from compare_models function
        metric: Metric to compare
        save_path: Path to save figure (optional)
    """
    model_names = list(comparison.keys())
    scores = [comparison[name][metric] for name in model_names]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars = ax.bar(model_names, scores, color='skyblue', edgecolor='navy', linewidth=1.5)
    
    # Add value labels on bars
    for bar, score in zip(bars, scores):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.,
            height,
            f'{score:.4f}',
            ha='center',
            va='bottom',
            fontweight='bold',
        )
    
    ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=12)
    ax.set_title(f'Model Comparison - {metric.replace("_", " ").title()}', fontsize=14, fontweight='bold')
    ax.set_ylim([0, max(scores) * 1.1])
    ax.grid(axis='y', alpha=0.3)
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Model comparison saved to {save_path}")
    
    plt.show()


def plot_label_distribution(
    labels: np.ndarray,
    label_names: List[str],
    save_path: Optional[str] = None,
) -> None:
    """
    Plot distribution of labels in the dataset.
    
    Args:
        labels: Label array (n_samples, n_labels)
        label_names: Names of labels
        save_path: Path to save figure (optional)
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Count positive samples for each label
    counts = labels.sum(axis=0)
    total = len(labels)
    percentages = (counts / total) * 100
    
    bars = ax.bar(label_names, counts, color='coral', edgecolor='darkred', linewidth=1.5)
    
    # Add percentage labels
    for bar, count, pct in zip(bars, counts, percentages):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.,
            height,
            f'{int(count)}\n({pct:.1f}%)',
            ha='center',
            va='bottom',
            fontweight='bold',
        )
    
    ax.set_ylabel('Number of Positive Samples', fontsize=12)
    ax.set_title('Label Distribution in Dataset', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Label distribution saved to {save_path}")
    
    plt.show()
