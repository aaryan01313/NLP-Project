"""SQLAlchemy 2.x engine, session factory, and FastAPI dependency for PostgreSQL."""

from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from database.config import db_settings


def _build_engine(url: str):
    kwargs: dict[str, object] = {
        "echo": db_settings.sql_echo,
        "pool_pre_ping": True,
        "future": True,
    }
    if not url.startswith("sqlite"):
        kwargs["pool_size"] = db_settings.pool_size
        kwargs["max_overflow"] = db_settings.max_overflow
    else:
        kwargs["connect_args"] = {"check_same_thread": False}
    return create_engine(url, **kwargs)


engine = _build_engine(db_settings.database_url)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
)


class Base(DeclarativeBase):
    """Base declarative class for all PostgreSQL ORM models."""


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency that yields a transactional database session."""
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def check_connection() -> tuple[bool, str]:
    """Verify PostgreSQL connectivity and return (ok, version_or_error)."""
    try:
        with engine.connect() as conn:
            version = conn.execute(text("SELECT version()")).scalar_one()
        return True, str(version)
    except Exception as exc:
        return False, str(exc)
