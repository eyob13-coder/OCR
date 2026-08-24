"""Health and metadata routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from eotc_ocr import __version__

from ..deps import AuthContext, get_auth_context
from ..rate_limit import usage_summary
from ..schemas import EngineStatus, HealthResponse

router = APIRouter(tags=["meta"])


@router.get("/healthz", response_model=HealthResponse)
def healthz(request: Request) -> HealthResponse:
    registry = request.app.state.engines
    engines = [
        EngineStatus(name=engine.name, available=engine.is_available())
        for engine in registry.statuses()
    ]
    return HealthResponse(status="ok", version=__version__, engines=engines)


@router.get("/v1/me")
def me(request: Request, auth: AuthContext = Depends(get_auth_context)) -> dict:
    database = request.app.state.db
    settings = request.app.state.settings
    summary = usage_summary(database, auth.user.id)
    return {
        "email": auth.user.email,
        "created_at": auth.user.created_at.isoformat(),
        "usage": summary,
        "limits": {
            "hourly": settings.rate_limit_hourly,
            "daily": settings.rate_limit_daily,
        },
    }
