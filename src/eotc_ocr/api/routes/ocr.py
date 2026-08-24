"""OCR route: authenticated image -> text endpoint."""

from __future__ import annotations

import io
import time

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status

from ..deps import AuthContext, get_auth_context
from ..models import Database
from ..rate_limit import record_usage
from ..schemas import OcrResult
from ..engines.base import EngineError
from ..engines.registry import EngineRegistry

router = APIRouter(prefix="/v1", tags=["ocr"])

_ALLOWED_CONTENT_TYPES = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/bmp": ".bmp",
    "image/tiff": ".tiff",
}


def _load_upload_image(upload: UploadFile, max_bytes: int):
    if upload.content_type not in _ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported content type '{upload.content_type}'. "
            f"Allowed: {', '.join(sorted(_ALLOWED_CONTENT_TYPES))}",
        )
    payload = upload.file.read(max_bytes + 1)
    if len(payload) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Image exceeds the {max_bytes // (1024 * 1024)} MB limit",
        )
    from PIL import Image, UnidentifiedImageError

    try:
        image = Image.open(io.BytesIO(payload))
        image.load()
    except UnidentifiedImageError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is not a valid image",
        ) from exc
    return image


@router.post("/ocr", response_model=OcrResult)
def run_ocr(
    request: Request,
    auth: AuthContext = Depends(get_auth_context),
    file: UploadFile = File(...),
    engine: str = Form("auto"),
    language: str | None = Form(None),
) -> OcrResult:
    """Recognize text in an uploaded document image."""
    settings = request.app.state.settings
    registry: EngineRegistry = request.app.state.engines
    database: Database = request.app.state.db

    image = _load_upload_image(file, settings.max_upload_bytes)

    try:
        selected = registry.get(engine)
    except EngineError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    lang = language or settings.tesseract_lang

    started = time.perf_counter()
    try:
        result = selected.recognize(image, lang)
        status_str = "ok"
    except EngineError as exc:
        record_usage(database, auth.user.id, selected.name, "error")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)
        ) from exc
    duration_ms = int((time.perf_counter() - started) * 1000)

    record_usage(database, auth.user.id, result.engine, status_str)
    remaining_today = max(0, settings.rate_limit_daily - (auth.daily_used + 1))
    return OcrResult(
        text=result.text,
        engine=result.engine,
        language=result.language,
        duration_ms=duration_ms,
        remaining_today=remaining_today,
    )
