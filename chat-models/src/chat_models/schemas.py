"""Request and response models."""

from typing import Self

from langchain_core.messages import AIMessage
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """A question for the model."""

    query: str = Field(min_length=1)
    user: str | None = Field(
        default=None, min_length=1, description="Name to greet, using the system prompt"
    )


class ChatResponse(BaseModel):
    """The model's answer, in the same shape for every provider."""

    answer: str
    model: str | None
    input_tokens: int | None
    output_tokens: int | None

    @classmethod
    def from_message(cls, message: AIMessage) -> Self:
        """Create a response from a LangChain message."""
        usage = message.usage_metadata
        return cls(
            answer=message.text,
            model=message.response_metadata.get("model_name"),
            input_tokens=usage["input_tokens"] if usage else None,
            output_tokens=usage["output_tokens"] if usage else None,
        )
