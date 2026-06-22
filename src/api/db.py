"""PostgreSQL request logging for the OCR API.

Uses asyncpg for non-blocking database operations.  If the database
is unavailable, requests are still served — logging failures are
caught and printed as warnings instead of crashing the API.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger("eotc_ocr.api.db")

# Module-level pool reference, set via ``init_db`` / ``close_db``.
_pool: Any = None


async def init_db(database_url: str) -> None:
    """Create the asyncpg connection pool and ensure the table exists.

    Parameters
    ----------
    database_url : str
        PostgreSQL DSN, e.g.
        ``postgresql://user:pass@host:5432/dbname``.
    """
    global _pool
    try:
        import asyncpg

        _pool = await asyncpg.create_pool(dsn=database_url, min_size=1, max_size=5)
        async with _pool.acquire() as conn:
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ocr_requests (
                    id              SERIAL PRIMARY KEY,
                    request_id      TEXT NOT NULL,
                    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    source_type     TEXT NOT NULL,
                    confidence      DOUBLE PRECISION,
                    processing_ms   DOUBLE PRECISION
                );
                """
            )
        logger.info("Database pool initialised and ocr_requests table ready.")
    except Exception as exc:
        logger.warning("Database init failed — request logging disabled: %s", exc)
        _pool = None


async def close_db() -> None:
    
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None
        logger.info("Database pool closed.")


async def log_request(
    request_id: str,
    source_type: str,
    confidence_overall: float,
    processing_time_ms: float,
) -> None:
    """Insert a request log row into ``ocr_requests``.

    Silently warns on failure so the API response is never blocked.

    Parameters
    ----------
    request_id : str
        Unique identifier for the OCR request.
    source_type : str
        Document type (manuscript, hymn_page, mixed).
    confidence_overall : float
        Overall OCR confidence score.
    processing_time_ms : float
        Total processing time in milliseconds.
    """
    if _pool is None:
        logger.debug("DB pool unavailable — skipping log for %s", request_id)
        return
    try:
        async with _pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO ocr_requests (request_id, created_at, source_type, confidence, processing_ms)
                VALUES ($1, $2, $3, $4, $5)
                """,
                request_id,
                datetime.now(timezone.utc),
                source_type,
                confidence_overall,
                processing_time_ms,
            )
    except Exception as exc:
        logger.warning("Failed to log request %s: %s", request_id, exc)
