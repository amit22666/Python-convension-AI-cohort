import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from chat_models.config import Settings
from chat_models.llm import build_messages, create_chat_model


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


def test_openai_is_the_default_provider():
    model = create_chat_model(Settings(_env_file=None, openai_api_key="openai-key"))
    assert model.model_name == "gpt-5-mini"
    assert model.openai_api_key.get_secret_value() == "openai-key"


def test_groq_needs_only_its_own_key():
    settings = Settings(_env_file=None, llm_provider="groq", groq_api_key="groq-key")
    model = create_chat_model(settings)
    assert model.openai_api_base == "https://api.groq.com/openai/v1"
    assert model.openai_api_key.get_secret_value() == "groq-key"


@pytest.mark.parametrize("provider", ["openai", "groq"])
def test_key_for_chosen_provider_is_required(provider):
    with pytest.raises(ValidationError, match=f"{provider.upper()}_API_KEY"):
        Settings(_env_file=None, llm_provider=provider)


def test_only_question_is_sent_without_user():
    assert build_messages("Hi") == [HumanMessage("Hi")]


def test_system_prompt_includes_user():
    system, question = build_messages("Hi", "Dhruv")
    assert isinstance(system, SystemMessage)
    assert "Greet the user: Dhruv respectfully" in system.content
    assert question == HumanMessage("Hi")
