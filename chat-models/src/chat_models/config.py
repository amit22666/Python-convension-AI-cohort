"""Application settings."""

from typing import Literal, Self

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings read from environment variables or a `.env` file."""

    model_config = SettingsConfigDict(
        env_file=".env", env_ignore_empty=True, extra="ignore"
    )

    llm_provider: Literal["openai", "groq"] = "openai"
    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-5-mini"
    groq_api_key: SecretStr | None = None
    groq_model: str = "openai/gpt-oss-120b"

    @model_validator(mode="after")
    def check_provider_key(self) -> Self:
        """Require an API key for the chosen provider only."""
        key_name = f"{self.llm_provider}_api_key"
        if getattr(self, key_name) is None:
            raise ValueError(
                f"{key_name.upper()} is required when LLM_PROVIDER={self.llm_provider}"
            )
        return self
