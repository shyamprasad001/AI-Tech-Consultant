"""SQLAlchemy engine and session management isolated to Task 3 Meeting-to-Scope."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings


class Task3Base(DeclarativeBase):
    """Base declarative class for Task 3 Meeting-to-Scope ORM models."""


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


def create_task3_engine(database_url: str | None = None, echo: bool = False) -> Engine:
    """Create a SQLAlchemy engine for Task 3 version history and approval persistence."""
    settings = get_settings()
    resolved_url = database_url or settings.task3_database_url
    _prepare_sqlite_directory(resolved_url)

    connect_args: dict[str, object] = {}
    if make_url(resolved_url).get_backend_name() == "sqlite":
        connect_args["check_same_thread"] = False

    return create_engine(
        resolved_url,
        echo=echo or settings.task3_database_echo,
        future=True,
        connect_args=connect_args,
    )


engine = create_task3_engine()
Task3SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
)


def init_task3_db(target_engine: Engine | None = None) -> None:
    """Create Task 3 database tables if they do not exist."""
    import app.models  # noqa: F401

    Task3Base.metadata.create_all(bind=target_engine or engine)


def get_task3_db() -> Generator[Session, None, None]:
    """Yield a scoped SQLAlchemy session for Task 3 FastAPI dependencies."""
    db = Task3SessionLocal()
    try:
        yield db
    finally:
        db.close()


def check_task3_db_health(db: Session) -> tuple[bool, str, str | None]:
    """Verify Task 3 relational database connectivity."""
    dialect = db.bind.dialect.name if db.bind is not None else "unknown"
    try:
        db.execute(text("SELECT 1"))
        return True, dialect, None
    except Exception as exc:  # pragma: no cover
        return False, dialect, str(exc)
