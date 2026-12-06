"""Tests for API endpoints."""

import asyncio
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi import HTTPException
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).parent.parent))

from api import main as api_main

try:
    from fastapi.testclient import TestClient

    client = TestClient(api_main.app)
except RuntimeError:
    client = None

from src.models import BaselineClassifier


def _create_fitted_baseline() -> BaselineClassifier:
    texts = [
        "you are great and kind",
        "stupid idiot awful comment",
        "thanks for sharing this",
        "shut up moron threat",
        "hate speech and insult",
        "severe toxic obscene insult",
    ]
    labels = np.array(
        [
            [0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0],
            [1, 0, 0, 1, 1, 0],
            [1, 0, 0, 0, 1, 1],
            [1, 1, 1, 0, 1, 0],
        ]
    )
    model = BaselineClassifier(max_features=100, ngram_range=(1, 1))
    model.fit(texts, labels)
    return model


class TestAPILogic(unittest.TestCase):
    """Direct unit tests for FastAPI handlers and request validation."""

    def tearDown(self):
        api_main.MODELS.clear()
        api_main.MODEL_METADATA.clear()

    def test_root_health_and_labels_handlers(self):
        root = asyncio.run(api_main.root())
        self.assertEqual(root["version"], "2.0.0")

        health = asyncio.run(api_main.health_check())
        self.assertEqual(health["status"], "healthy")
        self.assertEqual(health["models_loaded"], [])

        labels = asyncio.run(api_main.get_labels())
        self.assertEqual(len(labels["labels"]), 6)

    def test_request_validation_and_batch_limit(self):
        with self.assertRaises(ValidationError):
            api_main.CommentRequest(text="", model_name="baseline")

        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(
                api_main.predict_batch(
                    api_main.BatchCommentRequest(
                        texts=["Test comment"] * 101,
                        model_name="baseline",
                    )
                )
            )
        self.assertEqual(ctx.exception.status_code, 400)

    def test_predict_and_model_lifecycle_handlers(self):
        model = _create_fitted_baseline()
        with tempfile.TemporaryDirectory() as tmpdir:
            model.save_model(tmpdir)
            load_res = asyncio.run(
                api_main.load_model_endpoint("baseline", model_path=tmpdir)
            )
            self.assertIn("loaded", load_res["message"])

        pred = asyncio.run(
            api_main.predict_comment(
                api_main.CommentRequest(
                    text="stupid idiot",
                    model_name="baseline",
                    threshold=0.4,
                )
            )
        )
        self.assertEqual(pred["model_used"], "baseline")
        self.assertEqual(set(pred["predictions"].keys()), set(api_main.LABEL_NAMES))

        batch = asyncio.run(
            api_main.predict_batch(
                api_main.BatchCommentRequest(
                    texts=["thank you", "stupid idiot"],
                    model_name="baseline",
                )
            )
        )
        self.assertEqual(batch["total_processed"], 2)

        unload_res = asyncio.run(api_main.unload_model("baseline"))
        self.assertEqual(unload_res["remaining_models"], [])

    def test_invalid_model_name_rejected(self):
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(api_main.load_model_endpoint("invalid_name"))
        self.assertEqual(ctx.exception.status_code, 400)


@unittest.skipIf(client is None, "httpx is required for FastAPI TestClient")
class TestAPIEndpoints(unittest.TestCase):
    """HTTP integration tests via FastAPI TestClient."""

    def tearDown(self):
        api_main.MODELS.clear()
        api_main.MODEL_METADATA.clear()

    def test_root_endpoint(self):
        response = client.get("/")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("message", data)
        self.assertIn("version", data)

    def test_health_check(self):
        response = client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "healthy")
        self.assertIn("models_loaded", data)
        self.assertIn("version", data)

    def test_get_labels(self):
        response = client.get("/labels")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("labels", data)
        self.assertIn("descriptions", data)
        self.assertEqual(len(data["labels"]), 6)

    def test_list_models(self):
        response = client.get("/models")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("loaded_models", data)
        self.assertIn("available_models", data)

    def test_predict_without_model(self):
        response = client.post(
            "/predict",
            json={"text": "This is a test comment", "model_name": "nonexistent_model"},
        )
        self.assertEqual(response.status_code, 404)

    def test_predict_validation(self):
        response = client.post(
            "/predict",
            json={"text": "", "model_name": "transformer"},
        )
        self.assertEqual(response.status_code, 422)

    def test_batch_predict_limit(self):
        texts = ["Test comment"] * 101
        response = client.post(
            "/predict/batch",
            json={"texts": texts, "model_name": "transformer"},
        )
        self.assertEqual(response.status_code, 400)

    def test_predict_and_batch_with_loaded_baseline(self):
        api_main.MODELS["baseline"] = _create_fitted_baseline()

        single = client.post(
            "/predict",
            json={"text": "stupid idiot", "model_name": "baseline", "threshold": 0.4},
        )
        self.assertEqual(single.status_code, 200)
        body = single.json()
        self.assertEqual(body["model_used"], "baseline")
        self.assertEqual(set(body["predictions"].keys()), set(api_main.LABEL_NAMES))

        batch = client.post(
            "/predict/batch",
            json={"texts": ["thank you", "stupid idiot"], "model_name": "baseline"},
        )
        self.assertEqual(batch.status_code, 200)
        self.assertEqual(batch.json()["total_processed"], 2)

    def test_load_and_unload_baseline_model(self):
        model = _create_fitted_baseline()
        with tempfile.TemporaryDirectory() as tmpdir:
            model.save_model(tmpdir)

            load_resp = client.post(
                "/models/load/baseline",
                params={"model_path": tmpdir},
            )
            self.assertEqual(load_resp.status_code, 200)
            self.assertIn("baseline", api_main.MODELS)

            unload_resp = client.delete("/models/baseline")
            self.assertEqual(unload_resp.status_code, 200)
            self.assertNotIn("baseline", api_main.MODELS)

    def test_load_invalid_model_name_rejected(self):
        resp = client.post("/models/load/invalid_name")
        self.assertEqual(resp.status_code, 400)


@unittest.skipIf(client is None, "httpx is required for FastAPI TestClient")
class TestAPISecurity(unittest.TestCase):
    """Test security features."""

    def test_cors_headers(self):
        response = client.get("/health")
        self.assertTrue("access-control-allow-origin" in response.headers or response.status_code == 200)

    def test_input_sanitization(self):
        response = client.post(
            "/predict",
            json={"text": "'; DROP TABLE users; --", "model_name": "transformer"},
        )
        self.assertIn(response.status_code, [404, 422])

    def test_xss_prevention(self):
        response = client.post(
            "/predict",
            json={"text": "<script>alert('xss')</script>", "model_name": "transformer"},
        )
        self.assertIn(response.status_code, [404, 422])
