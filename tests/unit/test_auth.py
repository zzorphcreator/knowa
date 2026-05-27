import os
import sys
import pytest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

with patch.dict(os.environ, {
    "DATABASE_URL": "postgresql://x:x@localhost/x",
    "OPENAI_API_KEY": "sk-test",
    "API_KEY": "correct-key",
    "OPENAI_MODEL": "gpt-4o",
}):
    from fastapi import FastAPI, Depends
    from fastapi.testclient import TestClient
    from knowa.api.middleware.auth import require_api_key

_app = FastAPI()

@_app.get("/test")
async def _guarded(key: str = Depends(require_api_key)):
    return {"ok": True}

_client = TestClient(_app, raise_server_exceptions=False)


def test_valid_key_passes():
    res = _client.get("/test", headers={"X-API-Key": "correct-key"})
    assert res.status_code == 200


def test_missing_key_returns_401():
    res = _client.get("/test")
    assert res.status_code == 401


def test_wrong_key_returns_401():
    res = _client.get("/test", headers={"X-API-Key": "wrong-key"})
    assert res.status_code == 401


def test_empty_key_returns_401():
    res = _client.get("/test", headers={"X-API-Key": ""})
    assert res.status_code == 401
