"""Application configuration using Pydantic Settings."""

from functools import lru_cache
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "Multi-Model Document Summarizer & LLM Evaluation API"
    app_version: str = "1.0.0"
    app_env: str = "development"
    log_level: str = "INFO"

    # Hugging Face Encoder-Decoder settings
    default_hf_model: str = "sshleifer/distilbart-cnn-12-6"
    hf_device: str = "auto"
    hf_cache_dir: Path = Path("./.cache/huggingface")
    allow_hf_model_download: bool = True

    # LangChain / LLM API keys and defaults
    gemini_api_key: str | None = Field(default=None)
    default_gemini_model: str = "gemini-4-hydrogen"

    openai_api_key: str | None = Field(default=None)
    default_openai_model: str = "gpt-4o-mini"

    anthropic_api_key: str | None = Field(default=None)
    default_anthropic_model: str = "claude-sonnet-4-5"

    # LLM-as-a-judge configuration
    judge_provider: str = "gemini"
    judge_model: str = "gemini-4-hydrogen"

    # Chunking defaults
    default_chunk_size: int = Field(default=1800, ge=200, le=12000)
    default_chunk_overlap: int = Field(default=200, ge=0, le=2000)

    # Prompt registry and observability traces
    prompts_dir: Path = Path("./prompts")
    trace_db_path: Path = Path("./logs/traces.db")
    trace_jsonl_path: Path = Path("./logs/traces.jsonl")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
