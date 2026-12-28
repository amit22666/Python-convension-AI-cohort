"""FastAPI application for Class 01."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

import httpx
from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from llm_fundamentals.config import Settings
from llm_fundamentals.llm import create_chat_completion, create_client

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the settings and share one HTTP client between all requests."""
    settings = Settings()
    async with create_client(settings) as client:
        app.state.settings = settings
        app.state.client = client
        yield


app = FastAPI(title="LLM Fundamentals", lifespan=lifespan)


class ChatRequest(BaseModel):
    """A question for the model."""

    query: str = Field(min_length=1)


def get_settings(request: Request) -> Settings:
    """Return the settings loaded at startup."""
    return request.app.state.settings


def get_client(request: Request) -> httpx.AsyncClient:
    """Return the shared HTTP client."""
    return request.app.state.client


@app.exception_handler(httpx.HTTPError)
async def handle_llm_error(request: Request, exc: httpx.HTTPError) -> JSONResponse:
    """Turn a failed LLM call into a 502 or 504 response."""
    logger.error("LLM call failed: %s", exc)
    if isinstance(exc, httpx.TimeoutException):
        return JSONResponse({"detail": "The LLM took too long to answer"}, 504)
    return JSONResponse({"detail": "The LLM call failed"}, 502)


@app.post("/api/v1/chat")
async def chat(
    body: ChatRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    client: Annotated[httpx.AsyncClient, Depends(get_client)],
) -> dict[str, Any]:
    """Return the raw chat completion, to show what an LLM API sends back."""
    return await create_chat_completion(
        client, model=settings.groq_model, query=body.query
    )
