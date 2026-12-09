"""Application settings loaded from environment variables and `.env`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = REPO_ROOT / ".env"


class Settings(BaseSettings):
    """Runtime configuration for the Task 1 Knowledge Brain service."""

    model_config = SettingsConfigDict(
        env_file=str(DEFAULT_ENV_FILE) if DEFAULT_ENV_FILE.exists() else ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Environment & logging
    app_env: str = Field(default="development", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    service_name: str = "task1-knowledge-brain"
    service_version: str = "0.1.0"

    # Anthropic / Claude API placeholders (no hardcoded keys)
    anthropic_api_key: str | None = Field(default=None, alias="ANTHROPIC_API_KEY")
    anthropic_base_url: str = Field(default="https://api.anthropic.com", alias="ANTHROPIC_BASE_URL")
    anthropic_model: str = Field(default="claude-sonnet-4-20250514", alias="ANTHROPIC_MODEL")
    anthropic_vision_model: str = Field(
        default="claude-sonnet-4-20250514",
        alias="ANTHROPIC_VISION_MODEL",
    )
    anthropic_max_tokens: int = Field(default=2048, alias="ANTHROPIC_MAX_TOKENS")
    anthropic_timeout_seconds: int = Field(default=60, alias="ANTHROPIC_TIMEOUT_SECONDS")

    # Embedding & vector store settings
    embedding_provider: str = Field(default="sentence-transformers", alias="EMBEDDING_PROVIDER")
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5", alias="EMBEDDING_MODEL")
    embedding_dimension: int = Field(default=384, alias="EMBEDDING_DIMENSION")
    vector_store_backend: Literal["chroma", "sqlite"] = Field(
        default="chroma",
        alias="VECTOR_STORE_BACKEND",
    )
    vector_store_path: str = Field(default="./data/chroma", alias="VECTOR_STORE_PATH")

    # Retrieval & grounding settings
    retrieval_search_mode: Literal["semantic", "keyword", "hybrid"] = Field(
        default="hybrid",
        alias="RETRIEVAL_SEARCH_MODE",
    )
    retrieval_semantic_weight: float = Field(default=0.65, alias="RETRIEVAL_SEMANTIC_WEIGHT")
    retrieval_keyword_weight: float = Field(default=0.35, alias="RETRIEVAL_KEYWORD_WEIGHT")
    retrieval_min_relevance_score: float = Field(
        default=0.15,
        alias="RETRIEVAL_MIN_RELEVANCE_SCORE",
    )
    retrieval_candidate_multiplier: int = Field(
        default=3,
        alias="RETRIEVAL_CANDIDATE_MULTIPLIER",
    )

    # Relational database
    database_url: str = Field(
        default="sqlite:///./data/knowledge_brain.db",
        alias="DATABASE_URL",
    )
    database_echo: bool = Field(default=False, alias="DATABASE_ECHO")

    # Crawler politeness settings (for upcoming ingestion phase)
    crawler_user_agent: str = Field(
        default="BusinessLabsTechConsultantBot/0.1",
        alias="CRAWLER_USER_AGENT",
    )
    crawler_respect_robots_txt: bool = Field(default=True, alias="CRAWLER_RESPECT_ROBOTS_TXT")
    crawler_rate_limit_seconds: float = Field(default=1.5, alias="CRAWLER_RATE_LIMIT_SECONDS")
    crawler_max_concurrent_requests: int = Field(
        default=2,
        alias="CRAWLER_MAX_CONCURRENT_REQUESTS",
    )
    crawler_request_timeout_seconds: int = Field(
        default=20,
        alias="CRAWLER_REQUEST_TIMEOUT_SECONDS",
    )
    crawler_max_retries: int = Field(default=3, alias="CRAWLER_MAX_RETRIES")

    # Multimodal & escalation / evaluation storage settings
    image_cache_dir: str = Field(default="./data/images", alias="IMAGE_CACHE_DIR")
    image_max_bytes: int = Field(default=5_242_880, alias="IMAGE_MAX_BYTES")
    image_fetch_timeout_seconds: int = Field(default=15, alias="IMAGE_FETCH_TIMEOUT_SECONDS")
    eval_cases_path: str = Field(
        default="./task1-knowledge-brain/evaluation/escalation_eval_cases.jsonl",
        alias="EVAL_CASES_PATH",
    )

    # Service bind settings
    task1_host: str = Field(default="127.0.0.1", alias="TASK1_HOST")
    task1_port: int = Field(default=8001, alias="TASK1_PORT")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
