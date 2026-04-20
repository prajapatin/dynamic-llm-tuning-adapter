"""
Smoke tests for the Dynamic LLM Tuning Adapter API.

These tests monkeypatch the model manager so they can run without a GPU
or the actual Llama model weights.
"""

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def mock_model_manager():
    """
    Patch model_manager so the FastAPI lifespan doesn't attempt to
    load the real model.
    """
    with patch("src.model_manager.model_manager") as mm_mock:
        mm_mock._base_loaded = True
        mm_mock.active_adapter = "customer"
        mm_mock.load_base_model = MagicMock()
        mm_mock.set_adapter = MagicMock(side_effect=lambda ut: ut)
        yield mm_mock


@pytest.fixture()
def client(mock_model_manager):
    """Create a test client with the mocked model manager."""
    from src.api.app import app

    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestHealthEndpoint:
    def test_health_returns_ok(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True

    def test_health_lists_adapters(self, client):
        response = client.get("/health")
        data = response.json()
        assert "customer" in data["available_adapters"]
        assert "partner" in data["available_adapters"]


class TestAdaptersEndpoint:
    def test_list_adapters(self, client):
        response = client.get("/adapters")
        assert response.status_code == 200
        data = response.json()
        assert "customer" in data["adapters"]
        assert "partner" in data["adapters"]


class TestGenerateEndpoint:
    @patch("src.api.routes.generate_response")
    def test_generate_customer(self, mock_gen, client):
        mock_gen.return_value = {
            "user_type": "customer",
            "adapter_used": "customer",
            "prompt": "Where is my order?",
            "response": "Hey there! Your order is on its way!",
        }
        response = client.post(
            "/generate",
            json={"prompt": "Where is my order?", "user_type": "customer"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["user_type"] == "customer"
        assert data["adapter_used"] == "customer"
        assert "order" in data["response"].lower()

    @patch("src.api.routes.generate_response")
    def test_generate_partner(self, mock_gen, client):
        mock_gen.return_value = {
            "user_type": "partner",
            "adapter_used": "partner",
            "prompt": "Where is my order?",
            "response": "Dear Partner, your order has been dispatched.",
        }
        response = client.post(
            "/generate",
            json={"prompt": "Where is my order?", "user_type": "partner"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["user_type"] == "partner"
        assert data["adapter_used"] == "partner"

    def test_generate_invalid_user_type(self, client):
        response = client.post(
            "/generate",
            json={"prompt": "Hello", "user_type": "admin"},
        )
        assert response.status_code == 422  # Pydantic validation error

    def test_generate_empty_prompt(self, client):
        response = client.post(
            "/generate",
            json={"prompt": "", "user_type": "customer"},
        )
        assert response.status_code == 422

    @patch("src.api.routes.generate_response")
    def test_generate_with_optional_params(self, mock_gen, client):
        mock_gen.return_value = {
            "user_type": "customer",
            "adapter_used": "customer",
            "prompt": "Hello",
            "response": "Hi there!",
        }
        response = client.post(
            "/generate",
            json={
                "prompt": "Hello",
                "user_type": "customer",
                "max_new_tokens": 100,
                "temperature": 0.5,
            },
        )
        assert response.status_code == 200
        # Verify optional params were forwarded
        _, kwargs = mock_gen.call_args
        assert kwargs.get("max_new_tokens") == 100
        assert kwargs.get("temperature") == 0.5


class TestAdapterRegistry:
    def test_get_adapter_info_valid(self):
        from src.adapter_registry import get_adapter_info

        info = get_adapter_info("customer")
        assert info.name == "customer"
        info = get_adapter_info("partner")
        assert info.name == "partner"

    def test_get_adapter_info_invalid(self):
        from src.adapter_registry import get_adapter_info

        with pytest.raises(ValueError, match="Unknown user_type"):
            get_adapter_info("admin")

    def test_list_adapters(self):
        from src.adapter_registry import list_adapters

        adapters = list_adapters()
        assert "customer" in adapters
        assert "partner" in adapters
        assert "description" in adapters["customer"]
