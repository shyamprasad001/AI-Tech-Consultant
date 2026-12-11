"""Runtime configuration for Task 3 Meeting-to-Scope pipeline."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = REPO_ROOT / ".env"


class MeetingScopeSettings(BaseSettings):
    """Configuration loaded from `.env` and environment variables."""

    model_config = SettingsConfigDict(
        env_file=str(DEFAULT_ENV_FILE) if DEFAULT_ENV_FILE.exists() else ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = Field(default="development", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # Anthropic / Claude API settings
    anthropic_api_key: str | None = Field(default=None, alias="ANTHROPIC_API_KEY")
    anthropic_base_url: str = Field(default="https://api.anthropic.com", alias="ANTHROPIC_BASE_URL")
    anthropic_model: str = Field(default="claude-sonnet-4-20250514", alias="ANTHROPIC_MODEL")
    anthropic_max_tokens: int = Field(default=2500, alias="ANTHROPIC_MAX_TOKENS")
    anthropic_timeout_seconds: float = Field(default=60.0, alias="ANTHROPIC_TIMEOUT_SECONDS")

    # Long-transcript chunking parameters
    transcript_chunk_max_chars: int = Field(default=2800, alias="TRANSCRIPT_CHUNK_MAX_CHARS")
    transcript_chunk_max_turns: int = Field(default=14, alias="TRANSCRIPT_CHUNK_MAX_TURNS")
    transcript_chunk_overlap_turns: int = Field(default=2, alias="TRANSCRIPT_CHUNK_OVERLAP_TURNS")

    # Task 1 Knowledge Brain HTTP settings (never import Task 1 internals)
    task1_host: str = Field(default="127.0.0.1", alias="TASK1_HOST")
    task1_port: int = Field(default=8001, alias="TASK1_PORT")
    task1_base_url: str | None = Field(default=None, alias="TASK1_BASE_URL")
    task1_timeout_seconds: float = Field(default=15.0, alias="TASK1_TIMEOUT_SECONDS")
    task1_max_retries: int = Field(default=1, alias="TASK1_MAX_RETRIES")

    # Configurable proposal pricing defaults
    proposal_hourly_rate: float = Field(default=150.0, alias="PROPOSAL_HOURLY_RATE")
    proposal_currency: str = Field(default="USD", alias="PROPOSAL_CURRENCY")
    proposal_tax_rate_percent: float = Field(default=0.0, alias="PROPOSAL_TAX_RATE_PERCENT")

    # Task 3 service & database settings
    task3_host: str = Field(default="127.0.0.1", alias="TASK3_HOST")
    task3_port: int = Field(default=8003, alias="TASK3_PORT")
    task3_database_url: str = Field(
        default="sqlite:///./data/meeting_to_scope.db",
        alias="TASK3_DATABASE_URL",
    )
    task3_database_echo: bool = Field(default=False, alias="TASK3_DATABASE_ECHO")

    @model_validator(mode="after")
    def _resolve_task1_base_url(self) -> MeetingScopeSettings:
        if not self.task1_base_url:
            self.task1_base_url = f"http://{self.task1_host}:{self.task1_port}"
        else:
            self.task1_base_url = self.task1_base_url.rstrip("/")
        return self


@lru_cache(maxsize=1)
def get_settings() -> MeetingScopeSettings:
    """Return cached Task 3 settings instance."""
    return MeetingScopeSettings()
