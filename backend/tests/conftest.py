"""Shared fixtures for the API tests."""

import pytest
from fastapi.testclient import TestClient

from backend.app import main, settings
from backend.tests.helpers import ROOT

SAMPLE = ROOT / "data" / "processed" / "sample.jpg"


@pytest.fixture(scope="module")
def real_client():
    """The API with the real ONNX model, exactly as served locally (rate limit lifted for this module only)."""
    saved = settings.RECOGNIZER, settings.RATE_LIMIT
    settings.RECOGNIZER, settings.RATE_LIMIT = "onnx", 100000
    try:
        with TestClient(main.app) as c:
            yield c
    finally:
        settings.RECOGNIZER, settings.RATE_LIMIT = saved


@pytest.fixture
def fresh_client(monkeypatch):
    """The API with the fake model and an empty rate-limit table, for request-handling checks."""
    monkeypatch.setattr(settings, "RECOGNIZER", "fake")
    with TestClient(main.app) as c:
        yield c


@pytest.fixture(scope="session")
def sample_bytes() -> bytes:
    if not SAMPLE.exists():
        pytest.skip("data/processed/sample.jpg missing (written by notebook 05)")
    return SAMPLE.read_bytes()
