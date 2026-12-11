"""Settings from environment variables and .env."""

from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: Literal["ollama", "anthropic", "openai", "fake"] = "ollama"
    llm_model: str = "qwen3:8b"
    embedding_provider: Literal["ollama", "openai", "none"] = "ollama"
    embedding_model: str = "nomic-embed-text"
    ollama_base_url: str = "http://localhost:11434"
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    openai_base_url: str = ""
    llm_judge: bool = True
    data_dir: Path = Path("data")
