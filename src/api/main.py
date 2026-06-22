"""FastAPI application for Ethiopian Orthodox OCR inference."""

from __future__ import annotations

import base64
import io
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, UploadFile, Security, status, Depends
from fastapi.security import APIKeyHeader
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from api.config import settings
from api.db import close_db, init_db, log_request
from api.models import (
    ApprovalWebhookRequest,
    ApprovalWebhookResponse,
    BBox,
    DetectedLanguage,
    HealthResponse,
    OCRRequest,
    OCRResponse,
    RequestedOutput,
    SourceType,
    SymbolResult,
    WordResult,
)
from eotc_ocr.models.ocr_engine import OCREngine

logger = logging.getLogger("eotc_ocr.api")

# Module-level engine reference, set during lifespan startup.
_engine: OCREngine | None = None

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=True)

async def get_api_key(api_key: str = Security(api_key_header)):
    if api_key != settings.API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API Key",
        )
    return api_key


# ── Lifespan ─────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown hook.

    * Startup: load the OCR engine, open the DB pool.
    * Shutdown: close the DB pool.
    """
    global _engine
    logging.basicConfig(level=settings.LOG_LEVEL)
    logger.info("Starting EOTC OCR API v%s", settings.API_VERSION)

    _engine = OCREngine(model_path=settings.MODEL_PATH)
    logger.info("OCR engine loaded (model_path=%s)", settings.MODEL_PATH)

    if settings.DB_ENABLED:
        await init_db(settings.DATABASE_URL)

    yield

    await close_db()
    logger.info("EOTC OCR API shut down.")


# App factory

app = FastAPI(
    title="Ethiopian Orthodox OCR API",
    description=(
        "Production-ready OCR microservice for Ge'ez, Amharic, and "
        "mixed Ethiopian Orthodox manuscripts, hymn books, and "
        "liturgical texts."
    ),
    version=settings.API_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Helpers


def _get_engine() -> OCREngine:
    """Return the loaded OCR engine or raise 503."""
    if _engine is None or not _engine.is_loaded:
        raise HTTPException(status_code=503, detail="OCR engine is not ready.")
    return _engine


async def _read_image_from_upload(file: UploadFile) -> np.ndarray:
    """Read an uploaded file into a numpy RGB array."""
    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as exc:
        raise HTTPException(
            status_code=422, detail=f"Cannot decode image: {exc}"
        ) from exc
    return np.array(image)


def _decode_base64_image(data: str) -> np.ndarray:
    """Decode a base64 string into a numpy RGB array."""
    try:
        raw = base64.b64decode(data)
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(
            status_code=422, detail=f"Invalid base64 image: {exc}"
        ) from exc
    return np.array(image)


async def _fetch_url_image(url: str) -> np.ndarray:
    """Fetch an image from a URL and return as numpy array."""
    try:
        import httpx

        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            image = Image.open(io.BytesIO(resp.content)).convert("RGB")
            return np.array(image)
    except Exception as exc:
        raise HTTPException(
            status_code=422, detail=f"Failed to fetch image from URL: {exc}"
        ) from exc


def _build_response(
    request_id: str,
    result: dict[str, Any],
    requested_output: RequestedOutput,
    total_ms: float,
) -> OCRResponse:
    """Transform raw engine output into the API response model."""
    from utils.review_flagging import generate_review_report
    
    words = [
        WordResult(
            text=w["text"],
            confidence=w["confidence"],
            bbox=BBox(**w["bbox"]),
        )
        for w in result.get("words", [])
    ]

    symbols = [
        SymbolResult(
            type=s["type"],
            bbox=BBox(**s["bbox"]),
            confidence=s["confidence"],
        )
        for s in result.get("symbols", [])
    ]

    low_conf = [w.bbox for w in words if w.confidence < 0.7]

    # Map engine language string to enum
    lang_str = result.get("language", "mixed")
    language = DetectedLanguage(lang_str) if lang_str in DetectedLanguage.__members__ else DetectedLanguage.mixed

    # Filter output based on requested_output
    if requested_output == RequestedOutput.text:
        words = []
        symbols = []
        low_conf = []
    elif requested_output == RequestedOutput.symbols_only:
        words = []

    confidence_overall = round(result.get("confidence", 0.0), 4)
    
    review_report = None
    if confidence_overall < 0.8:
        review_report = generate_review_report(result, threshold=0.7)

    return OCRResponse(
        request_id=request_id,
        extracted_text=result.get("text", ""),
        language=language,
        confidence_overall=confidence_overall,
        words=words,
        symbols_detected=symbols,
        low_confidence_regions=low_conf,
        processing_time_ms=round(total_ms, 2),
        review_report=review_report,
    )


# ── Endpoints


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health_check() -> HealthResponse:
    """Lightweight health check for load balancers and orchestrators."""
    return HealthResponse(
        status="healthy",
        version=settings.API_VERSION,
        model_loaded=_engine is not None and _engine.is_loaded,
    )


@app.post("/ocr/process", response_model=OCRResponse, tags=["ocr"], dependencies=[Depends(get_api_key)])
async def ocr_process(
    background_tasks: BackgroundTasks,
    file: UploadFile | None = File(default=None),
    source_type: str = Form(default="manuscript"),
    requested_output: str = Form(default="text_with_boxes"),
    include_sync_manifest: bool = Query(default=False, description="Whether to include a word-level audio sync manifest."),
    audio_duration_ms: int = Query(default=60000, description="Estimated audio duration in ms (required if include_sync_manifest=true)."),
) -> OCRResponse:
    """Process an image through the Ethiopic OCR engine.

    Accepts **either**:

    * A multipart file upload (``file`` field) with optional form
      fields ``source_type`` and ``requested_output``.

    Returns structured OCR results matching the ``OCRResponse`` schema.
    """
    start = time.perf_counter()
    request_id = str(uuid.uuid4())
    engine = _get_engine()

    # Resolve source_type and requested_output from form
    src_type = SourceType(source_type)
    req_output = RequestedOutput(requested_output)

    # Resolve image source
    if file is not None:
        image = await _read_image_from_upload(file)
    else:
        raise HTTPException(
            status_code=422,
            detail="No image file provided. Upload a file, or use /ocr/process/json instead.",
        )

    # Run inference
    result = engine.predict(image)
    total_ms = (time.perf_counter() - start) * 1000

    response = _build_response(request_id, result, req_output, total_ms)
    
    if include_sync_manifest:
        from utils.sync_formatter import format_for_sync
        # Convert response words back to a dict format for the utility
        ocr_dict = {"words": [w.model_dump() for w in response.words]}
        response.sync_manifest = format_for_sync(ocr_dict, audio_duration_ms)

    # Background: log to PostgreSQL
    background_tasks.add_task(
        log_request,
        request_id=request_id,
        source_type=src_type.value,
        confidence_overall=response.confidence_overall,
        processing_time_ms=response.processing_time_ms,
    )

    return response


@app.post(
    "/ocr/process/json",
    response_model=OCRResponse,
    tags=["ocr"],
    summary="Process image via JSON body",
    dependencies=[Depends(get_api_key)]
)
async def ocr_process_json(
    body: OCRRequest,
    background_tasks: BackgroundTasks,
) -> OCRResponse:
    """Process an image submitted as JSON (base64 or URL).

    This is a convenience endpoint that only accepts JSON bodies,
    avoiding multipart ambiguity for programmatic clients.
    """
    start = time.perf_counter()
    request_id = str(uuid.uuid4())
    engine = _get_engine()

    if body.image_base64:
        image = _decode_base64_image(body.image_base64)
    elif body.image_url:
        image = await _fetch_url_image(body.image_url)
    else:
        raise HTTPException(
            status_code=422,
            detail="Provide either image_base64 or image_url in the JSON body.",
        )

    result = engine.predict(image)
    total_ms = (time.perf_counter() - start) * 1000

    response = _build_response(request_id, result, body.requested_output, total_ms)

    background_tasks.add_task(
        log_request,
        request_id=request_id,
        source_type=body.source_type.value,
        confidence_overall=response.confidence_overall,
        processing_time_ms=response.processing_time_ms,
    )

    return response


async def run_rag_indexing_pipeline(request: ApprovalWebhookRequest) -> None:
    """Run the full RAG indexer pipeline for an approved manuscript."""
    try:
        from pipelines.rag_indexer import RAGIndexer
        indexer = RAGIndexer()
        
        # Soft delete any existing chunks for this manuscript to avoid duplicates
        await indexer.delete_manuscript(request.manuscript_id)
        
        # 1. Chunk
        chunks = indexer.chunk_text(request.text, request.language)
        
        # 2. Embed
        embedded_chunks = await indexer.embed_chunks(chunks)
        
        # 3. Upsert
        result = await indexer.upsert_to_vectordb(
            chunks=embedded_chunks, 
            manuscript_id=request.manuscript_id, 
            approved_by=request.approved_by
        )
        logger.info("RAG Indexer inserted %d rows for manuscript %s", result.inserted_rows, request.manuscript_id)
    except Exception as e:
        logger.error("RAG Indexing pipeline failed for %s: %s", request.manuscript_id, e)


@app.post("/ocr/approved", response_model=ApprovalWebhookResponse, status_code=202, tags=["qa", "rag"], dependencies=[Depends(get_api_key)])
async def ocr_approved_webhook(
    body: ApprovalWebhookRequest,
    background_tasks: BackgroundTasks,
) -> ApprovalWebhookResponse:
    """Webhook triggered when QA committee approves OCR output.
    
    This queues the document for text chunking, embedding generation 
    via OpenAI, and upsertion into the pgvector database for RAG.
    """
    background_tasks.add_task(run_rag_indexing_pipeline, body)
    
    return ApprovalWebhookResponse(
        status="accepted",
        manuscript_id=body.manuscript_id,
        message="Manuscript approved and queued for RAG indexing."
    )
