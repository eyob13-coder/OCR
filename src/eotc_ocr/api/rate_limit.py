"""Per-key rate limiting backed by the usage_events table."""

from __future__ import annotations

import datetime as dt

from sqlalchemy import func, select

from .models import Database, UsageEvent


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _as_utc(value: dt.datetime) -> dt.datetime:
    """SQLite returns naive datetimes; treat them as UTC."""
    if value.tzinfo is None:
        return value.replace(tzinfo=dt.timezone.utc)
    return value


class RateLimitExceeded(Exception):
    def __init__(self, scope: str, retry_after_seconds: int) -> None:
        super().__init__(f"Rate limit exceeded ({scope})")
        self.scope = scope
        self.retry_after_seconds = retry_after_seconds


def _retry_after(last_window_end: dt.datetime) -> int:
    remaining = (last_window_end - _utcnow()).total_seconds()
    return max(1, int(remaining))


def _window_stats(db: Database, user_id: int, window: dt.timedelta) -> tuple[int, dt.datetime | None]:
    """Return (count, oldest_event_at) for events inside the rolling window."""
    cutoff = _utcnow() - window
    with db.session() as session:
        count = session.scalar(
            select(func.count())
            .select_from(UsageEvent)
            .where(UsageEvent.user_id == user_id, UsageEvent.created_at >= cutoff)
        )
        oldest = session.scalar(
            select(func.min(UsageEvent.created_at))
            .select_from(UsageEvent)
            .where(UsageEvent.user_id == user_id, UsageEvent.created_at >= cutoff)
        )
    return int(count or 0), _as_utc(oldest) if oldest else None


def count_recent(db: Database, user_id: int) -> tuple[int, int]:
    hourly, _ = _window_stats(db, user_id, dt.timedelta(hours=1))
    daily, _ = _window_stats(db, user_id, dt.timedelta(days=1))
    return hourly, daily


def enforce_limits(db: Database, user_id: int, hourly_limit: int, daily_limit: int) -> tuple[int, int]:
    daily_count, daily_oldest = _window_stats(db, user_id, dt.timedelta(days=1))
    if daily_count >= daily_limit:
        window_end = (daily_oldest or _utcnow()) + dt.timedelta(days=1)
        raise RateLimitExceeded("daily", _retry_after(window_end))
    hourly_count, hourly_oldest = _window_stats(db, user_id, dt.timedelta(hours=1))
    if hourly_count >= hourly_limit:
        window_end = (hourly_oldest or _utcnow()) + dt.timedelta(hours=1)
        raise RateLimitExceeded("hourly", _retry_after(window_end))
    return hourly_count, daily_count


def record_usage(db: Database, user_id: int, engine: str, status: str) -> None:
    with db.session() as session:
        session.add(UsageEvent(user_id=user_id, engine=engine, status=status))
        session.commit()


def usage_summary(db: Database, user_id: int) -> dict[str, int]:
    hourly, daily = count_recent(db, user_id)
    return {"last_hour": hourly, "last_24h": daily}
