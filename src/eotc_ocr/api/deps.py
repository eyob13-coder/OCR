"""Shared FastAPI dependencies: database session, settings, auth, rate limits."""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Depends, Header, HTTPException, Request, status
from sqlalchemy import select

from .config import ApiSettings
from .models import User
from .rate_limit import RateLimitExceeded, enforce_limits
from .security import hash_api_key


def get_db(request: Request):
    database = request.app.state.db
    with database.session() as session:
        yield session


@dataclass(frozen=True)
class AuthContext:
    user: User
    hourly_used: int
    daily_used: int


def get_auth_context(
    request: Request,
    db=Depends(get_db),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> AuthContext:
    if not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-API-Key header",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    key_hash = hash_api_key(x_api_key)
    user = db.scalar(select(User).where(User.api_key_hash == key_hash))
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
        )
    settings: ApiSettings = request.app.state.settings
    try:
        hourly_used, daily_used = enforce_limits(
            request.app.state.db,
            user.id,
            settings.rate_limit_hourly,
            settings.rate_limit_daily,
        )
    except RateLimitExceeded as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded ({exc.scope}). Try again later.",
            headers={"Retry-After": str(exc.retry_after_seconds)},
        ) from exc
    return AuthContext(user=user, hourly_used=hourly_used, daily_used=daily_used)
