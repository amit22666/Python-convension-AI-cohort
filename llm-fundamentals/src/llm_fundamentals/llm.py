"""Calls to the Groq chat completions API."""

from typing import Any

import httpx

from llm_fundamentals.config import Settings

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
# LLM answers can take much longer than httpx's default of 5 seconds.
TIMEOUT_SECONDS = 60
SYSTEM_PROMPT = "You are a Senior AI Architect. Answer user questions precisely."


def create_client(settings: Settings) -> httpx.AsyncClient:
    """Create an HTTP client that is authenticated with Groq."""
    api_key = settings.groq_api_key.get_secret_value()
    return httpx.AsyncClient(
        base_url=GROQ_BASE_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=TIMEOUT_SECONDS,
    )


async def create_chat_completion(
    client: httpx.AsyncClient, *, model: str, query: str
) -> dict[str, Any]:
    """Send a question to the model and return the provider's full response.

    Raises:
        httpx.HTTPError: If the request fails or Groq returns an error status.
    """
    response = await client.post(
        "/chat/completions",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": query},
            ],
        },
    )
    response.raise_for_status()
    return response.json()
