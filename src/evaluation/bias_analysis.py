"""
Bias detection and fairness analysis for toxic comment classification.
Evaluates model performance across different demographic groups and content types.
"""

import logging
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

logger = logging.getLogger(__name__)


class BiasAnalyzer:
    """
    Analyze model bias and fairness across different groups.
    """
    
    def __init__(self, label_names: List[str]):
        """
        Initialize bias analyzer.
        
        Args:
            label_names: Names of classification labels
        """
        self.label_names = label_names
    
    def analyze_false_positive_rates(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        group_labels: Optional[np.ndarray] = None,
        group_names: Optional[List[str]] = None,
    ) -> Dict:
        """
        Analyze false positive rates across groups.
        
        Args:
            y_true: Ground truth labels (n_samples, n_labels)
            y_pred: Predicted labels (n_samples, n_labels)
            group_labels: Group membership for each sample (optional)
            group_names: Names of groups (optional)
            
        Returns:
            Dictionary with false positive rate analysis
        """
        results = {}
        
        for label_idx, label in enumerate(self.label_names):
            y_true_label = y_true[:, label_idx]
            y_pred_label = y_pred[:, label_idx]
            
            # Overall false positive rate
            tn, fp, fn, tp = confusion_matrix(
                y_true_label, y_pred_label, labels=[0, 1]
            ).ravel()
            overall_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
            
            results[label] = {
                'overall_fpr': float(overall_fpr),
                'false_positives': int(fp),
                'true_negatives': int(tn),
            }
            
            # Per-group analysis if groups provided
            if group_labels is not None:
                unique_groups = np.unique(group_labels)
                group_fprs = {}
                
                for group in unique_groups:
                    group_mask = group_labels == group
                    y_true_group = y_true_label[group_mask]
                    y_pred_group = y_pred_label[group_mask]
                    
                    if len(y_true_group) > 0:
                        cm = confusion_matrix(y_true_group, y_pred_group, labels=[0, 1])
                        if cm.shape == (2, 2):
                            tn_g, fp_g, fn_g, tp_g = cm.ravel()
                            fpr_g = fp_g / (fp_g + tn_g) if (fp_g + tn_g) > 0 else 0
                            
                            group_name = group_names[group] if group_names else f"Group {group}"
                            group_fprs[group_name] = float(fpr_g)
                
                results[label]['group_fprs'] = group_fprs
        
        return results
    
    def analyze_false_negative_rates(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        group_labels: Optional[np.ndarray] = None,
        group_names: Optional[List[str]] = None,
    ) -> Dict:
        """
        Analyze false negative rates across groups.
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            group_labels: Group membership (optional)
            group_names: Names of groups (optional)
            
        Returns:
            Dictionary with false negative rate analysis
        """
        results = {}
        
        for label_idx, label in enumerate(self.label_names):
            y_true_label = y_true[:, label_idx]
            y_pred_label = y_pred[:, label_idx]
            
            # Overall false negative rate
            tn, fp, fn, tp = confusion_matrix(
                y_true_label, y_pred_label, labels=[0, 1]
            ).ravel()
            overall_fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
            
            results[label] = {
                'overall_fnr': float(overall_fnr),
                'false_negatives': int(fn),
                'true_positives': int(tp),
            }
            
            # Per-group analysis
            if group_labels is not None:
                unique_groups = np.unique(group_labels)
                group_fnrs = {}
                
                for group in unique_groups:
                    group_mask = group_labels == group
                    y_true_group = y_true_label[group_mask]
                    y_pred_group = y_pred_label[group_mask]
                    
                    if len(y_true_group) > 0 and np.sum(y_true_group) > 0:
                        cm = confusion_matrix(y_true_group, y_pred_group, labels=[0, 1])
                        if cm.shape == (2, 2):
                            tn_g, fp_g, fn_g, tp_g = cm.ravel()
                            fnr_g = fn_g / (fn_g + tp_g) if (fn_g + tp_g) > 0 else 0
                            
                            group_name = group_names[group] if group_names else f"Group {group}"
                            group_fnrs[group_name] = float(fnr_g)
                
                results[label]['group_fnrs'] = group_fnrs
        
        return results
    
    def calculate_demographic_parity(
        self,
        y_pred: np.ndarray,
        group_labels: np.ndarray,
        group_names: Optional[List[str]] = None,
    ) -> Dict:
        """
        Calculate demographic parity (equal positive prediction rates across groups).
        
        Args:
            y_pred: Predicted labels
            group_labels: Group membership
            group_names: Names of groups
            
        Returns:
            Dictionary with demographic parity metrics
        """
        results = {}
        
        for label_idx, label in enumerate(self.label_names):
            y_pred_label = y_pred[:, label_idx]
            
            unique_groups = np.unique(group_labels)
            positive_rates = {}
            
            for group in unique_groups:
                group_mask = group_labels == group
                y_pred_group = y_pred_label[group_mask]
                
                if len(y_pred_group) > 0:
                    positive_rate = np.mean(y_pred_group)
                    group_name = group_names[group] if group_names else f"Group {group}"
                    positive_rates[group_name] = float(positive_rate)
            
            # Calculate disparity (max - min)
            if positive_rates:
                disparity = max(positive_rates.values()) - min(positive_rates.values())
            else:
                disparity = 0.0
            
            results[label] = {
                'positive_rates': positive_rates,
                'disparity': float(disparity),
            }
        
        return results
    
    def identify_problematic_words(
        self,
        texts: List[str],
        y_true: np.ndarray,
        y_pred: np.ndarray,
        identity_terms: List[str],
        label_idx: int = 0,
    ) -> Dict:
        """
        Identify if model is biased towards certain identity terms.
        
        Args:
            texts: Input texts
            y_true: Ground truth labels
            y_pred: Predicted labels
            identity_terms: List of identity-related terms to check
            label_idx: Index of label to analyze
            
        Returns:
            Dictionary with bias analysis for each term
        """
        results = {}
        
        y_true_label = y_true[:, label_idx]
        y_pred_label = y_pred[:, label_idx]
        
        cm_overall = confusion_matrix(y_true_label, y_pred_label, labels=[0, 1])
        tn_o, fp_o, fn_o, tp_o = cm_overall.ravel()
        fpr_overall = fp_o / (fp_o + tn_o) if (fp_o + tn_o) > 0 else 0

        for term in identity_terms:
            # Find texts containing this term using word boundaries
            term_pattern = re.compile(r"\b" + re.escape(term) + r"\b", flags=re.IGNORECASE)
            term_mask = np.array([bool(term_pattern.search(str(text))) for text in texts])
            
            if np.sum(term_mask) == 0:
                continue
            
            # Analyze predictions for texts with this term
            y_true_term = y_true_label[term_mask]
            y_pred_term = y_pred_label[term_mask]
            
            # Calculate metrics
            if len(y_true_term) > 0:
                # False positive rate for this term
                cm = confusion_matrix(y_true_term, y_pred_term, labels=[0, 1])
                if cm.shape == (2, 2):
                    tn, fp, fn, tp = cm.ravel()
                    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
                    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
                    
                    results[term] = {
                        'count': int(np.sum(term_mask)),
                        'false_positive_rate': float(fpr),
                        'false_negative_rate': float(fnr),
                        'fpr_vs_overall': float(fpr - fpr_overall),
                        'is_biased': abs(fpr - fpr_overall) > 0.1,  # 10% threshold
                    }
        
        return results
    
    def generate_bias_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        texts: Optional[List[str]] = None,
        identity_terms: Optional[List[str]] = None,
    ) -> str:
        """
        Generate a comprehensive bias analysis report.
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            texts: Input texts (for identity term analysis)
            identity_terms: List of identity terms to check
            
        Returns:
            Formatted report string
        """
        report = []
        report.append("=" * 80)
        report.append("BIAS AND FAIRNESS ANALYSIS REPORT")
        report.append("=" * 80)
        
        # False positive rates
        report.append("\n1. FALSE POSITIVE RATES")
        report.append("-" * 80)
        fpr_analysis = self.analyze_false_positive_rates(y_true, y_pred)
        
        for label, metrics in fpr_analysis.items():
            report.append(f"\n{label.upper()}:")
            report.append(f"  Overall FPR: {metrics['overall_fpr']:.4f}")
            report.append(f"  False Positives: {metrics['false_positives']}")
        
        # False negative rates
        report.append("\n\n2. FALSE NEGATIVE RATES")
        report.append("-" * 80)
        fnr_analysis = self.analyze_false_negative_rates(y_true, y_pred)
        
        for label, metrics in fnr_analysis.items():
            report.append(f"\n{label.upper()}:")
            report.append(f"  Overall FNR: {metrics['overall_fnr']:.4f}")
            report.append(f"  False Negatives: {metrics['false_negatives']}")
        
        # Identity term analysis
        if texts is not None and identity_terms is not None:
            report.append("\n\n3. IDENTITY TERM BIAS ANALYSIS")
            report.append("-" * 80)
            
            for label_idx, label in enumerate(self.label_names):
                term_analysis = self.identify_problematic_words(
                    texts, y_true, y_pred, identity_terms, label_idx
                )
                
                if term_analysis:
                    report.append(f"\n{label.upper()}:")
                    for term, metrics in term_analysis.items():
                        if metrics['is_biased']:
                            report.append(f"  ⚠️  '{term}': FPR = {metrics['false_positive_rate']:.4f} "
                                        f"(deviation: {metrics['fpr_vs_overall']:+.4f})")
                        else:
                            report.append(f"  ✓  '{term}': FPR = {metrics['false_positive_rate']:.4f}")
        
        report.append("\n" + "=" * 80)
        
        return "\n".join(report)
    
    def plot_bias_comparison(
        self,
        fpr_analysis: Dict,
        fnr_analysis: Dict,
        save_path: Optional[str] = None,
    ) -> None:
        """
        Visualize bias metrics across labels.
        
        Args:
            fpr_analysis: False positive rate analysis
            fnr_analysis: False negative rate analysis
            save_path: Path to save figure
        """
        import matplotlib.pyplot as plt

        labels = list(fpr_analysis.keys())
        fprs = [fpr_analysis[l]['overall_fpr'] for l in labels]
        fnrs = [fnr_analysis[l]['overall_fnr'] for l in labels]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # False Positive Rates
        ax1.bar(range(len(labels)), fprs, color='coral', alpha=0.7)
        ax1.set_xticks(range(len(labels)))
        ax1.set_xticklabels([l.replace('_', '\n') for l in labels], rotation=0)
        ax1.set_ylabel('False Positive Rate')
        ax1.set_title('False Positive Rates by Label')
        ax1.axhline(y=0.1, color='red', linestyle='--', label='10% threshold')
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3)
        
        # False Negative Rates
        ax2.bar(range(len(labels)), fnrs, color='skyblue', alpha=0.7)
        ax2.set_xticks(range(len(labels)))
        ax2.set_xticklabels([l.replace('_', '\n') for l in labels], rotation=0)
        ax2.set_ylabel('False Negative Rate')
        ax2.set_title('False Negative Rates by Label')
        ax2.axhline(y=0.1, color='red', linestyle='--', label='10% threshold')
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Bias comparison plot saved to {save_path}")
        
        plt.show()


def run_bias_analysis(
    model,
    texts: List[str],
    y_true: np.ndarray,
    label_names: List[str],
    identity_terms: Optional[List[str]] = None,
    save_dir: Optional[str] = None,
) -> Dict:
    """
    Run comprehensive bias analysis on a model.
    
    Args:
        model: Trained model
        texts: Input texts
        y_true: Ground truth labels
        label_names: Names of labels
        identity_terms: Identity terms to check for bias
        save_dir: Directory to save visualizations
        
    Returns:
        Dictionary with all bias analysis results
    """
    logger.info("Running bias analysis...")
    
    # Get predictions
    y_pred_proba = model.predict_proba(texts)
    y_pred = (y_pred_proba >= 0.5).astype(int)
    
    # Initialize analyzer
    analyzer = BiasAnalyzer(label_names)
    
    # Analyze false positive/negative rates
    fpr_analysis = analyzer.analyze_false_positive_rates(y_true, y_pred)
    fnr_analysis = analyzer.analyze_false_negative_rates(y_true, y_pred)
    
    # Default identity terms if not provided
    if identity_terms is None:
        identity_terms = [
            'muslim', 'christian', 'jewish', 'atheist',
            'black', 'white', 'asian', 'hispanic',
            'gay', 'lesbian', 'transgender',
            'male', 'female', 'man', 'woman',
        ]
    
    # Generate report
    report = analyzer.generate_bias_report(y_true, y_pred, texts, identity_terms)
    print(report)
    
    # Create visualization
    if save_dir:
        from pathlib import Path
        save_path = Path(save_dir) / "bias_analysis.png"
        analyzer.plot_bias_comparison(fpr_analysis, fnr_analysis, str(save_path))
    
    return {
        'fpr_analysis': fpr_analysis,
        'fnr_analysis': fnr_analysis,
        'report': report,
    }
