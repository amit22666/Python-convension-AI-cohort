import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models import FakeListChatModel, GenericFakeChatModel
from langchain_core.messages import AIMessage
from openai import APIConnectionError, APITimeoutError

from chat_models.main import app
from chat_models.routes import get_chat_model

URL = "/api/v1/chat"
REQUEST = httpx.Request("POST", "https://example.com")


class FailingModel(FakeListChatModel):
    responses: list[str] = []
    error: Exception

    def _call(self, *args, **kwargs):
        raise self.error

    async def _astream(self, *args, **kwargs):
        raise self.error
        yield


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def use_model(model):
    app.dependency_overrides[get_chat_model] = lambda: model


def test_chat_returns_answer_and_usage(api):
    message = AIMessage(
        "Hello",
        response_metadata={"model_name": "test-model"},
        usage_metadata={"input_tokens": 3, "output_tokens": 1, "total_tokens": 4},
    )
    use_model(GenericFakeChatModel(messages=iter([message])))

    response = api.post(URL, json={"query": "Hi"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Hello",
        "model": "test-model",
        "input_tokens": 3,
        "output_tokens": 1,
    }


def test_stream_sends_one_event_per_chunk(api):
    # The fake model streams one character at a time.
    use_model(FakeListChatModel(responses=["a\nb"]))

    response = api.post(f"{URL}/stream", json={"query": "Hi"})

    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text == "data: a\n\ndata: \ndata: \n\ndata: b\n\n"


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (APITimeoutError(request=REQUEST), 504),
        (APIConnectionError(request=REQUEST), 502),
    ],
)
def test_provider_error_has_clear_status(api, error, status):
    use_model(FailingModel(error=error))
    assert api.post(URL, json={"query": "Hi"}).status_code == status


def test_stream_error_is_sent_as_event(api):
    use_model(FailingModel(error=APIConnectionError(request=REQUEST)))
    response = api.post(f"{URL}/stream", json={"query": "Hi"})
    assert "event: error\ndata: The LLM call failed" in response.text


@pytest.mark.parametrize("path", ["", "/stream"])
@pytest.mark.parametrize("body", [{}, {"query": ""}])
def test_invalid_request_is_rejected(api, path, body):
    assert api.post(URL + path, json=body).status_code == 422
