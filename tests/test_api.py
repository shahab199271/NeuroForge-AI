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


def test_concurrent_first_runtime_load(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, Event

    api._load_runtime.cache_clear()
    monkeypatch.setenv('NEUROFORGE_ADAPTER', 'local-test')
    entered = Event()
    release = Event()
    start = Barrier(2)
    calls = []
    runtime = (object(), object())

    def load(*args):
        calls.append(args)
        entered.set()
        assert release.wait(5)
        return runtime

    def request():
        start.wait(timeout=5)
        return api.get_runtime()

    monkeypatch.setattr(api, 'load_model', load)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(request) for _ in range(2)]
            try:
                assert entered.wait(5)
            finally:
                release.set()
            assert all(f.result(timeout=5) is runtime for f in futures)
        assert len(calls) == 1
    finally:
        api._load_runtime.cache_clear()
