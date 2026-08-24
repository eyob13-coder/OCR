"""FastAPI application factory for the EOTC OCR service."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .. import __version__
from .config import ApiSettings, load_settings
from .engines.base import EngineError
from .engines.registry import build_default_registry
from .models import Database
from .routes import auth, health, ocr


def create_app(settings: ApiSettings | None = None) -> FastAPI:
    settings = settings or load_settings()
    database = Database(settings.database_url)
    database.create_all()

    app = FastAPI(
        title="EOTC OCR API",
        description=(
            "OCR for Ethiopic/Amharic documents. Sign up to get an API key, "
            "then POST images to /v1/ocr."
        ),
        version=__version__,
    )
    app.state.db = database
    app.state.settings = settings
    app.state.engines = build_default_registry(
        tesseract_language=settings.tesseract_lang,
        model_path=settings.model_path,
    )

    if settings.allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.allowed_origins,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(ocr.router)

    @app.exception_handler(EngineError)
    async def engine_error_handler(request: Request, exc: EngineError):
        return JSONResponse(status_code=502, content={"detail": str(exc)})

    return app


app = create_app()
