"""SQLAlchemy engine and session management isolated to Task 2 Inbox Agent."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from inbox_agent.config import get_settings


class Task2Base(DeclarativeBase):
    """Base declarative class for Task 2 Inbox Agent ORM models."""


def _prepare_sqlite_directory(database_url: str) -> None:
    url = make_url(database_url)
    if url.get_backend_name() != "sqlite":
        return
    if not url.database or url.database == ":memory:":
        return
    db_path = Path(url.database)
    if not db_path.is_absolute():
        db_path = Path.cwd() / db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)


def create_task2_engine(database_url: str | None = None, echo: bool = False) -> Engine:
    """Create a SQLAlchemy engine for Task 2 persistence."""
    settings = get_settings()
    resolved_url = database_url or settings.task2_database_url
    _prepare_sqlite_directory(resolved_url)

    connect_args: dict[str, object] = {}
    if make_url(resolved_url).get_backend_name() == "sqlite":
        connect_args["check_same_thread"] = False

    return create_engine(
        resolved_url,
        echo=echo or settings.task2_database_echo,
        future=True,
        connect_args=connect_args,
    )


engine = create_task2_engine()
Task2SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
)


def init_task2_db(target_engine: Engine | None = None) -> None:
    """Create Task 2 database tables if they do not exist."""
    import inbox_agent.models  # noqa: F401

    Task2Base.metadata.create_all(bind=target_engine or engine)


def get_task2_db() -> Generator[Session, None, None]:
    """Yield a scoped SQLAlchemy session for Task 2 FastAPI dependencies."""
    db = Task2SessionLocal()
    try:
        yield db
    finally:
        db.close()


def check_task2_db_health(db: Session) -> tuple[bool, str, str | None]:
    """Verify relational database connectivity."""
    dialect = db.bind.dialect.name if db.bind is not None else "unknown"
    try:
        db.execute(text("SELECT 1"))
        return True, dialect, None
    except Exception as exc:  # pragma: no cover
        return False, dialect, str(exc)
