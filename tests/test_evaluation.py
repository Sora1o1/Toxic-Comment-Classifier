"""Tests for evaluation metrics and bias analysis modules."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluation import MetricsCalculator
from src.evaluation.bias_analysis import BiasAnalyzer

LABELS = ["toxic", "obscene", "insult"]


class TestMetricsCalculator(unittest.TestCase):
    """Unit tests for MetricsCalculator."""

    def test_calculate_metrics_with_probabilities(self):
        y_true = np.array([[1, 0, 1], [0, 0, 0], [1, 1, 0], [0, 0, 0]])
        y_pred = np.array([[1, 0, 0], [0, 0, 0], [1, 1, 0], [0, 0, 0]])
        y_prob = np.array(
            [
                [0.9, 0.1, 0.4],
                [0.1, 0.1, 0.1],
                [0.8, 0.7, 0.2],
                [0.2, 0.2, 0.1],
            ]
        )

        calc = MetricsCalculator(LABELS)
        metrics = calc.calculate_metrics(y_true, y_pred, y_prob)

        self.assertIn("macro_f1", metrics)
        self.assertIn("micro_f1", metrics)
        self.assertIn("macro_roc_auc", metrics)
        self.assertEqual(metrics["per_label"]["toxic"]["f1_score"], 1.0)
        self.assertEqual(metrics["per_label"]["obscene"]["f1_score"], 1.0)
        self.assertEqual(metrics["per_label"]["insult"]["f1_score"], 0.0)

    def test_single_class_roc_auc_returns_none(self):
        y_true = np.array([[0, 1, 0], [0, 0, 1]])
        y_pred = np.array([[0, 1, 0], [0, 0, 1]])
        y_prob = np.array([[0.1, 0.9, 0.2], [0.2, 0.1, 0.8]])

        calc = MetricsCalculator(LABELS)
        metrics = calc.calculate_metrics(y_true, y_pred, y_prob)

        self.assertIsNone(metrics["per_label"]["toxic"]["roc_auc"])
        self.assertEqual(metrics["per_label"]["obscene"]["roc_auc"], 1.0)

    def test_shape_and_empty_validation(self):
        calc = MetricsCalculator(LABELS)
        with self.assertRaises(ValueError):
            calc.calculate_metrics(np.zeros((0, 3)), np.zeros((0, 3)))
        with self.assertRaises(ValueError):
            calc.calculate_metrics(np.zeros((2, 3)), np.zeros((2, 2)))

    def test_confusion_matrices_shape(self):
        y_true = np.array([[1, 0, 1], [0, 1, 0]])
        y_pred = np.array([[1, 0, 0], [0, 1, 0]])
        cms = MetricsCalculator(LABELS).get_confusion_matrices(y_true, y_pred)

        self.assertEqual(set(cms.keys()), set(LABELS))
        self.assertEqual(cms["toxic"].shape, (2, 2))


class TestBiasAnalyzer(unittest.TestCase):
    """Unit tests for BiasAnalyzer."""

    def test_single_class_labels_do_not_crash(self):
        y_true = np.array([[0, 0, 0], [0, 0, 0]])
        y_pred = np.array([[0, 1, 0], [0, 0, 0]])
        analyzer = BiasAnalyzer(LABELS)

        fpr = analyzer.analyze_false_positive_rates(y_true, y_pred)
        fnr = analyzer.analyze_false_negative_rates(y_true, y_pred)

        self.assertEqual(fpr["toxic"]["overall_fpr"], 0.0)
        self.assertEqual(fpr["obscene"]["overall_fpr"], 0.5)
        self.assertEqual(fnr["toxic"]["overall_fnr"], 0.0)

    def test_word_boundary_identity_term_matching(self):
        texts = [
            "Human rights matter to everyone",
            "This man spoke clearly",
            "This woman also spoke clearly",
        ]
        y_true = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0]])
        y_pred = np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]])

        analyzer = BiasAnalyzer(LABELS)
        res = analyzer.identify_problematic_words(texts, y_true, y_pred, ["man"], label_idx=0)

        self.assertEqual(res["man"]["count"], 1)
        self.assertEqual(res["man"]["false_positive_rate"], 0.0)

    def test_demographic_parity_and_report(self):
        y_true = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0]])
        y_pred = np.array([[1, 0, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0]])
        groups = np.array([0, 0, 1, 1])

        analyzer = BiasAnalyzer(LABELS)
        parity = analyzer.calculate_demographic_parity(
            y_pred, groups, group_names=["GroupA", "GroupB"]
        )
        self.assertAlmostEqual(parity["toxic"]["disparity"], 1.0)

        report = analyzer.generate_bias_report(
            y_true,
            y_pred,
            texts=["a gay person", "a regular day", "good morning", "nice work"],
            identity_terms=["gay"],
        )
        self.assertIn("BIAS AND FAIRNESS ANALYSIS REPORT", report)
