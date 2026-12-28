"""Chat endpoints."""

import logging
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langchain_core.language_models import BaseChatModel
from openai import OpenAIError

from chat_models.llm import build_messages
from chat_models.schemas import ChatRequest, ChatResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])


def get_chat_model(request: Request) -> BaseChatModel:
    """Return the chat model created at startup."""
    return request.app.state.chat_model


ChatModel = Annotated[BaseChatModel, Depends(get_chat_model)]


@router.post("")
async def chat(body: ChatRequest, model: ChatModel) -> ChatResponse:
    """Return the complete answer."""
    message = await model.ainvoke(build_messages(body.query, body.user))
    return ChatResponse.from_message(message)


@router.post("/stream", response_class=EventSourceResponse)
async def stream(body: ChatRequest, model: ChatModel) -> AsyncIterator[ServerSentEvent]:
    """Stream the answer as server-sent events while it is generated."""
    try:
        async for chunk in model.astream(build_messages(body.query, body.user)):
            # Some chunks carry only metadata, such as token usage.
            if chunk.text:
                yield ServerSentEvent(raw_data=chunk.text)
    except OpenAIError:
        # The 200 status is already sent, so report the failure as an event.
        logger.exception("LLM stream failed")
        yield ServerSentEvent(event="error", raw_data="The LLM call failed")
