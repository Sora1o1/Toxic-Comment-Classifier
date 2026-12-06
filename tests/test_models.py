"""Tests for baseline and ensemble model wrappers."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import BaselineClassifier, EnsembleClassifier, create_ensemble

LABEL_NAMES = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]


class _DummyModel:
    """Minimal stub classifier returning fixed probabilities."""

    def __init__(self, probs: np.ndarray):
        self._probs = np.asarray(probs, dtype=float)

    def predict_proba(self, texts, **kwargs):
        return self._probs[: len(texts)]


class TestBaselineClassifier(unittest.TestCase):
    """Unit tests for BaselineClassifier."""

    def setUp(self):
        self.texts = [
            "thank you for your helpful guide",
            "you are an idiot and terrible",
            "great explanation and clean work",
            "shut up you stupid fool",
            "i will hurt you if you come back",
            "hate speech against specific groups",
            "extremely awful and abusive behavior",
            "wonderful contribution to the repo",
        ]
        self.labels = np.array(
            [
                [0, 0, 0, 0, 0, 0],
                [1, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0],
                [1, 0, 1, 0, 1, 0],
                [1, 1, 0, 1, 0, 0],
                [1, 0, 0, 0, 0, 1],
                [1, 1, 1, 0, 1, 0],
                [0, 0, 0, 0, 0, 0],
            ]
        )

    def test_fit_predict_and_empty_input(self):
        model = BaselineClassifier(max_features=200, ngram_range=(1, 1))
        model.fit(self.texts, self.labels)

        probs = model.predict_proba(["you are an idiot", "thank you"])
        self.assertEqual(probs.shape, (2, 6))
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))

        preds = model.predict(["you are an idiot", "thank you"], threshold=0.5)
        self.assertEqual(preds.shape, (2, 6))
        self.assertTrue(set(np.unique(preds)).issubset({0, 1}))

        empty_probs = model.predict_proba([])
        self.assertEqual(empty_probs.shape, (0, 6))

    def test_predict_before_fit_raises(self):
        model = BaselineClassifier(max_features=100)
        with self.assertRaises(ValueError):
            model.predict_proba(["hello"])

    def test_save_and_load_preserves_hyperparameters(self):
        model = BaselineClassifier(max_features=150, ngram_range=(1, 2), C=2.5, max_iter=500)
        model.fit(self.texts, self.labels)

        with tempfile.TemporaryDirectory() as tmpdir:
            model.save_model(tmpdir)
            loaded = BaselineClassifier.load_model(tmpdir)

            self.assertEqual(loaded.max_features, 150)
            self.assertEqual(loaded.ngram_range, (1, 2))
            self.assertEqual(loaded.C, 2.5)
            self.assertEqual(loaded.max_iter, 500)
            np.testing.assert_allclose(
                model.predict_proba(["you are stupid"]),
                loaded.predict_proba(["you are stupid"]),
            )

    def test_feature_importance(self):
        model = BaselineClassifier(max_features=100)
        model.fit(self.texts, self.labels)
        importance = model.get_feature_importance(LABEL_NAMES, top_n=3)

        self.assertEqual(set(importance.keys()), set(LABEL_NAMES))
        self.assertEqual(len(importance["toxic"]["positive"]), 3)


class TestEnsembleClassifier(unittest.TestCase):
    """Unit tests for EnsembleClassifier."""

    def test_weighted_voting_normalization(self):
        m1 = _DummyModel([[0.2, 0.8], [0.6, 0.4]])
        m2 = _DummyModel([[0.6, 0.2], [0.2, 0.8]])
        ensemble = EnsembleClassifier(
            models=[m1, m2],
            model_names=["m1", "m2"],
            weights=[3.0, 1.0],
            method="voting",
        )

        self.assertEqual(ensemble.weights, [0.75, 0.25])
        probs = ensemble.predict_proba(["a", "b"])
        expected = np.array([[0.3, 0.65], [0.5, 0.5]])
        np.testing.assert_allclose(probs, expected)

    def test_create_ensemble_and_validation(self):
        m1 = _DummyModel([[0.1, 0.9]])
        m2 = _DummyModel([[0.5, 0.5]])
        ensemble = create_ensemble(m1, m2, baseline_weight=0.3, transformer_weight=0.7)
        np.testing.assert_allclose(ensemble.predict_proba(["hi"]), [[0.38, 0.62]])

        with self.assertRaises(ValueError):
            EnsembleClassifier(models=[], model_names=[])
        with self.assertRaises(ValueError):
            EnsembleClassifier(models=[m1, m2], model_names=["only_one"])
        with self.assertRaises(ValueError):
            EnsembleClassifier(models=[m1, m2], model_names=["m1", "m2"], weights=[-1.0, 1.0])
        with self.assertRaises(ValueError):
            EnsembleClassifier(models=[m1, m2], model_names=["m1", "m2"], method="invalid")

    def test_save_and_load_ensemble_config(self):
        m1 = _DummyModel([[0.4, 0.6]])
        m2 = _DummyModel([[0.8, 0.2]])
        ensemble = EnsembleClassifier([m1, m2], ["m1", "m2"], weights=[0.2, 0.8])

        with tempfile.TemporaryDirectory() as tmpdir:
            ensemble.save_model(tmpdir)
            loaded = EnsembleClassifier.load_ensemble(tmpdir, [m1, m2])
            np.testing.assert_allclose(loaded.predict_proba(["x"]), [[0.72, 0.28]])

            with self.assertRaises(ValueError):
                EnsembleClassifier.load_ensemble(tmpdir, [m1])
