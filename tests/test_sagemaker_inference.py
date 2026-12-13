from pathlib import Path
import os
import subprocess

from fastapi.testclient import TestClient
from summarizer.inference import api
from summarizer.inference.sagemaker_api import app


class FakePredictor:
    def __init__(self, *args, **kwargs):
        pass

    def summarize(self, text):
        if not text.strip():
            raise api.InvalidInput("Text must not be empty")
        return {"summary": "Summary", "input_tokens": 2, "chunk_count": 1, "generation_seconds": 0.1}


def test_sagemaker_contract(monkeypatch):
    monkeypatch.setattr(api, "Summarizer", FakePredictor)
    with TestClient(app) as client:
        assert client.get("/ping").status_code == 200
        assert client.post("/ping").status_code == 200
        response = client.post("/invocations", json={"text": "Example article"})
        assert response.status_code == 200
        assert response.json()["summary"] == "Summary"
        assert client.post("/invocations", json={"text": " "}).status_code == 422
        assert client.post("/invocations", json={}).status_code == 422


def test_ping_requires_loaded_model(monkeypatch):
    monkeypatch.delattr(app.state, "predictor", raising=False)
    assert TestClient(app).get("/ping").status_code == 503


def test_serve_entrypoint_executes_uvicorn(tmp_path):
    fake = tmp_path / "uvicorn"
    fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    fake.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    script = Path(__file__).resolve().parents[1] / "docker/serve-entrypoint.sh"
    result = subprocess.run(["sh", str(script), "serve"], env=env, text=True, capture_output=True, check=True)
    assert result.stdout.splitlines() == ["summarizer.inference.sagemaker_api:app", "--host", "0.0.0.0", "--port", "8080"]
    assert subprocess.run(["sh", str(script), "unexpected"], env=env, capture_output=True).returncode == 2


def test_training_entrypoint_maps_sagemaker_train(tmp_path):
    fake = tmp_path / "summarizer-train"
    fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    fake.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    script = Path(__file__).resolve().parents[1] / "docker/train-entrypoint.sh"
    result = subprocess.run(["sh", str(script), "train", "--resume"], env=env, text=True, capture_output=True, check=True)
    assert result.stdout.splitlines() == ["--sagemaker", "--resume"]
    local = subprocess.run(["sh", str(script), "--resume"], env=env, text=True, capture_output=True, check=True)
    assert local.stdout.splitlines() == ["--resume"]
