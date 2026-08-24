"""Runtime configuration for the OCR API, loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "")
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class ApiSettings:
    database_url: str
    rate_limit_daily: int
    rate_limit_hourly: int
    max_upload_mb: int
    tesseract_lang: str
    model_path: str | None
    allowed_origins: list[str]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


def load_settings() -> ApiSettings:
    origins_raw = os.environ.get("EOTC_OCR_ALLOWED_ORIGINS", "")
    origins = [origin.strip() for origin in origins_raw.split(",") if origin.strip()]
    return ApiSettings(
        database_url=os.environ.get(
            "EOTC_OCR_DATABASE_URL", "sqlite:///./eotc_ocr.db"
        ),
        rate_limit_daily=_int_env("EOTC_OCR_RATE_LIMIT_DAILY", 500),
        rate_limit_hourly=_int_env("EOTC_OCR_RATE_LIMIT_HOURLY", 60),
        max_upload_mb=_int_env("EOTC_OCR_MAX_UPLOAD_MB", 10),
        tesseract_lang=os.environ.get("EOTC_OCR_TESSERACT_LANG", "amh"),
        model_path=os.environ.get("EOTC_OCR_MODEL_PATH") or None,
        allowed_origins=origins,
    )
