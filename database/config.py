"""Database configuration loaded from environment variables (.env supported).

Never hardcode real PostgreSQL credentials here. Copy `.env.example` to `.env`
and fill in your local PostgreSQL username and password.
"""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class DatabaseSettings(BaseSettings):
    """Connection and storage settings for local PostgreSQL."""

    database_url: str = (
        "postgresql+psycopg://USER:PASSWORD@localhost:5432/enterprise_knowledge_db"
    )
    test_database_url: str = (
        "postgresql+psycopg://USER:PASSWORD@localhost:5432/enterprise_knowledge_test_db"
    )
    sql_echo: bool = False
    pool_size: int = 5
    max_overflow: int = 10
    upload_dir: Path = BASE_DIR / "data" / "uploads"
    models_dir: Path = BASE_DIR / "data" / "models"

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def ensure_directories(self) -> None:
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)


db_settings = DatabaseSettings()
