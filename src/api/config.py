"""Environment-based configuration for the OCR API service."""

from __future__ import annotations

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """API service settings loaded from environment variables.

    All values have sensible defaults for local development.  In
    production, override via environment variables or a ``.env`` file.
    """

    DATABASE_URL: str = ""
    MODEL_PATH: str | None = None
    LOG_LEVEL: str = "INFO"
    CORS_ORIGINS: list[str] = ["*"]
    API_VERSION: str = "0.1.0"
    DB_ENABLED: bool = True
    OPENAI_API_KEY: str | None = None
    PGVECTOR_URL: str | None = None
    API_KEY: str = "change-me-in-production"

    model_config = {"env_prefix": "EOTC_", "env_file": ".env", "extra": "ignore"}


settings = Settings()
