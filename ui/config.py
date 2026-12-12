"""Runtime configuration for the BusinessLabs Python Web UI."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_FILE = REPO_ROOT / ".env"


class UISettings(BaseSettings):
    """Settings loaded from `.env` and environment variables for the UI server."""

    model_config = SettingsConfigDict(
        env_file=str(DEFAULT_ENV_FILE) if DEFAULT_ENV_FILE.exists() else ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = Field(default="development", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    ui_host: str = Field(default="127.0.0.1", alias="UI_HOST")
    ui_port: int = Field(default=8000, alias="UI_PORT")
    ui_timeout_seconds: float = Field(default=45.0, alias="UI_TIMEOUT_SECONDS")

    task1_host: str = Field(default="127.0.0.1", alias="TASK1_HOST")
    task1_port: int = Field(default=8001, alias="TASK1_PORT")
    task1_base_url: str | None = Field(default=None, alias="TASK1_BASE_URL")

    task2_host: str = Field(default="127.0.0.1", alias="TASK2_HOST")
    task2_port: int = Field(default=8002, alias="TASK2_PORT")
    task2_base_url: str | None = Field(default=None, alias="TASK2_BASE_URL")

    task3_host: str = Field(default="127.0.0.1", alias="TASK3_HOST")
    task3_port: int = Field(default=8003, alias="TASK3_PORT")
    task3_base_url: str | None = Field(default=None, alias="TASK3_BASE_URL")

    @model_validator(mode="after")
    def _resolve_urls(self) -> UISettings:
        self.task1_base_url = (
            self.task1_base_url.rstrip("/")
            if self.task1_base_url
            else f"http://{self.task1_host}:{self.task1_port}"
        )
        self.task2_base_url = (
            self.task2_base_url.rstrip("/")
            if self.task2_base_url
            else f"http://{self.task2_host}:{self.task2_port}"
        )
        self.task3_base_url = (
            self.task3_base_url.rstrip("/")
            if self.task3_base_url
            else f"http://{self.task3_host}:{self.task3_port}"
        )
        return self


@lru_cache(maxsize=1)
def get_ui_settings() -> UISettings:
    """Return cached UI settings."""
    return UISettings()
