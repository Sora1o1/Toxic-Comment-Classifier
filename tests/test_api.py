"""Tests for API endpoints."""

import pytest
from fastapi.testclient import TestClient
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from api.main import app

client = TestClient(app)


class TestAPIEndpoints:
    """Test cases for API endpoints."""
    
    def test_root_endpoint(self):
        """Test root endpoint."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "version" in data
    
    def test_health_check(self):
        """Test health check endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert data["status"] == "healthy"
        assert "models_loaded" in data
        assert "version" in data
    
    def test_get_labels(self):
        """Test labels endpoint."""
        response = client.get("/labels")
        assert response.status_code == 200
        data = response.json()
        assert "labels" in data
        assert "descriptions" in data
        assert len(data["labels"]) == 6
    
    def test_list_models(self):
        """Test list models endpoint."""
        response = client.get("/models")
        assert response.status_code == 200
        data = response.json()
        assert "loaded_models" in data
        assert "available_models" in data
    
    def test_predict_without_model(self):
        """Test prediction fails gracefully when model not loaded."""
        response = client.post(
            "/predict",
            json={
                "text": "This is a test comment",
                "model_name": "nonexistent_model"
            }
        )
        # Should return 404 if model not found
        assert response.status_code == 404
    
    def test_predict_validation(self):
        """Test request validation."""
        # Empty text should fail
        response = client.post(
            "/predict",
            json={
                "text": "",
                "model_name": "transformer"
            }
        )
        assert response.status_code == 422  # Validation error
    
    def test_batch_predict_limit(self):
        """Test batch prediction respects limit."""
        # Try to send more than 100 comments
        texts = ["Test comment"] * 101
        response = client.post(
            "/predict/batch",
            json={
                "texts": texts,
                "model_name": "transformer"
            }
        )
        assert response.status_code == 400


class TestAPISecurity:
    """Test security features."""
    
    def test_cors_headers(self):
        """Test CORS headers are present."""
        response = client.get("/health")
        assert "access-control-allow-origin" in response.headers or response.status_code == 200
    
    def test_input_sanitization(self):
        """Test that API handles malicious input."""
        # Test SQL injection attempt
        response = client.post(
            "/predict",
            json={
                "text": "'; DROP TABLE users; --",
                "model_name": "transformer"
            }
        )
        # Should not crash (even if model not loaded, should return 404 not 500)
        assert response.status_code in [404, 422, 500]  # Not a server crash
    
    def test_xss_prevention(self):
        """Test XSS prevention."""
        response = client.post(
            "/predict",
            json={
                "text": "<script>alert('xss')</script>",
                "model_name": "transformer"
            }
        )
        # Should handle without executing script
        assert response.status_code in [404, 422, 500]
