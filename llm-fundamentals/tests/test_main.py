import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from llm_fundamentals.config import Settings
from llm_fundamentals.main import app

URL = "/api/v1/chat"


@pytest.fixture
def fake_groq(monkeypatch):
    """Start the app with a fake Groq; tests set `handler` and read `requests`."""

    fake = SimpleNamespace(
        requests=[], handler=lambda request: httpx.Response(200, json={})
    )

    def handle(request):
        fake.requests.append(request)
        return fake.handler(request)

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "test-model")
    with TestClient(app) as api:
        # Keep the real client's URL and headers, and replace only the network.
        app.state.client._transport = httpx.MockTransport(handle)
        fake.api = api
        yield fake


def test_sends_messages_and_returns_raw_completion(fake_groq):
    completion = {"choices": [{"message": {"role": "assistant", "content": "Hello"}}]}
    fake_groq.handler = lambda request: httpx.Response(200, json=completion)

    response = fake_groq.api.post(URL, json={"query": "Hi"})

    assert response.status_code == 200
    assert response.json() == completion
    [request] = fake_groq.requests
    assert str(request.url) == "https://api.groq.com/openai/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer test-key"
    payload = json.loads(request.content)
    assert payload["model"] == "test-model"
    assert [m["role"] for m in payload["messages"]] == ["system", "user"]
    assert payload["messages"][1]["content"] == "Hi"


def test_provider_error_becomes_502(fake_groq):
    fake_groq.handler = lambda request: httpx.Response(401)
    assert fake_groq.api.post(URL, json={"query": "Hi"}).status_code == 502


def test_timeout_becomes_504(fake_groq):
    def time_out(request):
        raise httpx.ReadTimeout("too slow", request=request)

    fake_groq.handler = time_out
    assert fake_groq.api.post(URL, json={"query": "Hi"}).status_code == 504


@pytest.mark.parametrize("body", [{}, {"query": ""}])
def test_invalid_request_is_rejected(fake_groq, body):
    assert fake_groq.api.post(URL, json=body).status_code == 422
    assert fake_groq.requests == []


def test_api_key_is_required(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
