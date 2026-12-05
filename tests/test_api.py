# NeuroForge AI
# Maintainer: Shahab Baloochi

from fastapi.testclient import TestClient

from neuroforge import api


client = TestClient(api.app)


def test_health_without_model(monkeypatch):
    monkeypatch.delenv("NEUROFORGE_ADAPTER", raising=False)
    assert client.get("/health").json()["status"] == "missing_adapter"


def test_mocked_inference(monkeypatch):
    monkeypatch.setattr(api, "get_runtime", lambda: ("tokenizer", "model"))
    monkeypatch.setattr(api, "predict", lambda *args, **kwargs: ("positive", "positive"))
    response = client.post("/analyze", json={"text": "Loved the film."})
    assert response.status_code == 200
    assert response.json()["sentiment"] == "positive"


def test_invalid_request():
    response = client.post("/analyze", json={"text": ""})
    assert response.status_code == 422


def test_api_uses_configured_context_budget(monkeypatch):
    monkeypatch.setenv("NEUROFORGE_MAX_LENGTH", "512")
    monkeypatch.setattr(api, "get_runtime", lambda: ("tokenizer", "model"))
    captured = {}

    def prediction(text, tokenizer, model, *, max_length):
        captured["max_length"] = max_length
        return "positive", "positive"

    monkeypatch.setattr(api, "predict", prediction)
    assert client.post("/analyze", json={"text": "Great film."}).status_code == 200
    assert captured == {"max_length": 512}
