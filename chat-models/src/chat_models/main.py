"""FastAPI application for Class 02."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from openai import APITimeoutError, OpenAIError

from chat_models.config import Settings
from chat_models.llm import create_chat_model
from chat_models.routes import router

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Create one chat model and share it between all requests."""
    app.state.chat_model = create_chat_model(Settings())
    yield


app = FastAPI(title="Chat Models", lifespan=lifespan)
app.include_router(router)


@app.exception_handler(OpenAIError)
async def handle_llm_error(request: Request, exc: OpenAIError) -> JSONResponse:
    """Turn a failed LLM call into a 502 or 504 response."""
    logger.error("LLM call failed: %s", exc)
    if isinstance(exc, APITimeoutError):
        return JSONResponse({"detail": "The LLM took too long to answer"}, 504)
    return JSONResponse({"detail": "The LLM call failed"}, 502)
