"""Chat model and prompt creation."""

from importlib.resources import files

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.prompts import SystemMessagePromptTemplate
from langchain_openai import ChatOpenAI

from chat_models.config import Settings

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
TIMEOUT_SECONDS = 60
MAX_RETRIES = 5

SYSTEM_PROMPT = SystemMessagePromptTemplate.from_template(
    files("chat_models").joinpath("prompts/system_prompt.txt").read_text("utf-8")
)


def create_chat_model(settings: Settings) -> BaseChatModel:
    """Create the chat model for the provider chosen in the settings."""
    if settings.llm_provider == "groq":
        # Groq's API is OpenAI compatible: same class, different base URL.
        return ChatOpenAI(
            base_url=GROQ_BASE_URL,
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            temperature=0.9,
            timeout=TIMEOUT_SECONDS,
            max_retries=MAX_RETRIES,
        )
    return ChatOpenAI(
        api_key=settings.openai_api_key,
        model=settings.openai_model,
        timeout=TIMEOUT_SECONDS,
        max_retries=MAX_RETRIES,
    )


def build_messages(query: str, user: str | None = None) -> list[BaseMessage]:
    """Build the prompt, adding the system prompt when a user name is given."""
    question = HumanMessage(query)
    if user is None:
        return [question]
    return [SYSTEM_PROMPT.format(user=user), question]
