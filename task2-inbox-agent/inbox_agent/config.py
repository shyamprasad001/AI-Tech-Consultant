"""Runtime configuration for the Task 2 Inbox Agent."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = REPO_ROOT / ".env"


class InboxAgentSettings(BaseSettings):
    """Configuration loaded from environment variables and `.env`."""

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
    anthropic_max_tokens: int = Field(default=1500, alias="ANTHROPIC_MAX_TOKENS")
    anthropic_timeout_seconds: float = Field(default=60.0, alias="ANTHROPIC_TIMEOUT_SECONDS")

    # Task 1 Knowledge Brain HTTP settings (never import Task 1 internals)
    task1_host: str = Field(default="127.0.0.1", alias="TASK1_HOST")
    task1_port: int = Field(default=8001, alias="TASK1_PORT")
    task1_base_url: str | None = Field(default=None, alias="TASK1_BASE_URL")
    task1_timeout_seconds: float = Field(default=15.0, alias="TASK1_TIMEOUT_SECONDS")
    task1_max_retries: int = Field(default=1, alias="TASK1_MAX_RETRIES")

    # Task 2 service & persistence settings
    task2_host: str = Field(default="127.0.0.1", alias="TASK2_HOST")
    task2_port: int = Field(default=8002, alias="TASK2_PORT")
    task2_database_url: str = Field(
        default="sqlite:///./data/inbox_agent.db",
        alias="TASK2_DATABASE_URL",
    )
    task2_database_echo: bool = Field(default=False, alias="TASK2_DATABASE_ECHO")
    autonomy_streak_threshold: int = Field(default=20, alias="AUTONOMY_STREAK_THRESHOLD")
    pii_redaction_in_logs: bool = Field(default=True, alias="PII_REDACTION_IN_LOGS")

    @model_validator(mode="after")
    def _resolve_task1_base_url(self) -> InboxAgentSettings:
        if not self.task1_base_url:
            self.task1_base_url = f"http://{self.task1_host}:{self.task1_port}"
        else:
            self.task1_base_url = self.task1_base_url.rstrip("/")
        return self


@lru_cache(maxsize=1)
def get_settings() -> InboxAgentSettings:
    """Return cached settings instance."""
    return InboxAgentSettings()
