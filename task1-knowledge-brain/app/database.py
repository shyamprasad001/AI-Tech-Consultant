"""SQLAlchemy database engine, session management, and health probe helpers."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings


class Base(DeclarativeBase):
    """Base declarative class for Task 1 ORM models."""


def _prepare_sqlite_directory(database_url: str) -> None:
    """Create parent directory for file-backed SQLite URLs when missing."""
    url = make_url(database_url)
    if url.get_backend_name() != "sqlite":
        return
    if not url.database or url.database == ":memory:":
        return
    db_path = Path(url.database)
    if not db_path.is_absolute():
        db_path = Path.cwd() / db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)


def create_db_engine(database_url: str | None = None, echo: bool = False) -> Engine:
    """Build a SQLAlchemy engine configured for SQLite or PostgreSQL."""
    settings = get_settings()
    resolved_url = database_url or settings.database_url
    _prepare_sqlite_directory(resolved_url)

    connect_args: dict[str, object] = {}
    if make_url(resolved_url).get_backend_name() == "sqlite":
        connect_args["check_same_thread"] = False

    return create_engine(
        resolved_url,
        echo=echo or settings.database_echo,
        future=True,
        connect_args=connect_args,
    )


engine = create_db_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db(target_engine: Engine | None = None) -> None:
    """Create database tables if they do not already exist."""
    import app.models  # noqa: F401  # Ensure ORM models are registered on Base.metadata

    Base.metadata.create_all(bind=target_engine or engine)


def get_db() -> Generator[Session, None, None]:
    """Yield a scoped SQLAlchemy session for FastAPI route dependencies."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def check_db_health(db: Session) -> tuple[bool, str, str | None]:
    """Execute a lightweight query to verify relational database connectivity."""
    dialect = db.bind.dialect.name if db.bind is not None else "unknown"
    try:
        db.execute(text("SELECT 1"))
        return True, dialect, None
    except Exception as exc:  # pragma: no cover - defensive runtime guard
        return False, dialect, str(exc)
