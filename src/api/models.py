"""Pydantic v2 request and response models for the OCR API."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# Request enums 

class SourceType(str, Enum):
    """Classification of the input document type."""

    manuscript = "manuscript"
    hymn_page = "hymn_page"
    mixed = "mixed"


class RequestedOutput(str, Enum):
    """What kind of OCR output the caller wants."""

    text = "text"
    text_with_boxes = "text_with_boxes"
    symbols_only = "symbols_only"


# ── Request body (JSON with base64 or S3 URL) ───────────────────────

class OCRRequest(BaseModel):

    image_base64: Optional[str] = Field(
        default=None,
        description="Base64-encoded image bytes (PNG, JPEG, TIFF).",
    )
    image_url: Optional[str] = Field(
        default=None,
        description="Public or S3 URL to the image file.",
    )
    source_type: SourceType = Field(
        default=SourceType.manuscript,
        description="Type of document being processed.",
    )
    requested_output: RequestedOutput = Field(
        default=RequestedOutput.text_with_boxes,
        description="Desired output format.",
    )


class ApprovalWebhookRequest(BaseModel):
    """Payload received when QA committee approves an OCR output."""
    
    manuscript_id: str = Field(description="Unique identifier for the manuscript.")
    text: str = Field(description="The fully approved OCR text.")
    language: str = Field(description="Language of the manuscript text.")
    approved_by: str = Field(description="Username or ID of the QA reviewer.")


class ApprovalWebhookResponse(BaseModel):
    """Response returned to the QA system upon receiving the webhook."""
    
    status: str = Field(description="Status of the indexing job (e.g. 'accepted').")
    manuscript_id: str = Field(description="The manuscript_id that was queued.")
    message: str = Field(description="Human-readable status message.")


# Response models

class BBox(BaseModel):
    """Axis-aligned bounding box in pixel coordinates."""

    x: int = Field(description="Left edge x-coordinate.")
    y: int = Field(description="Top edge y-coordinate.")
    w: int = Field(description="Width in pixels.")
    h: int = Field(description="Height in pixels.")


class BBoxNormalized(BaseModel):
    """Axis-aligned bounding box in normalized coordinates (0.0 - 1.0)."""

    x: float = Field(description="Left edge x-coordinate.")
    y: float = Field(description="Top edge y-coordinate.")
    w: float = Field(description="Width.")
    h: float = Field(description="Height.")


class WordResult(BaseModel):
    """A single recognised word with its location and confidence."""

    text: str = Field(description="Recognised text content.")
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Recognition confidence (0.0–1.0).",
    )
    bbox: BBox = Field(description="Word bounding box in pixels.")
    bbox_normalized: Optional[BBoxNormalized] = Field(
        default=None, 
        description="Word bounding box in normalized coordinates."
    )


class SymbolResult(BaseModel):
    """A detected non-text symbol (hymn notation, cross marks, etc.)."""

    type: str = Field(description="Symbol category identifier.")
    bbox: BBox = Field(description="Symbol bounding box.")
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Detection confidence (0.0–1.0).",
    )


class DetectedLanguage(str, Enum):
    """Language detected in the processed document."""

    geez = "geez"
    amharic = "amharic"
    mixed = "mixed"


class OCRResponse(BaseModel):
    """Full OCR result returned by ``POST /ocr/process``."""

    request_id: str = Field(description="Unique identifier for this request.")
    extracted_text: str = Field(description="Full extracted text content.")
    language: DetectedLanguage = Field(
        description="Detected primary language.",
    )
    confidence_overall: float = Field(
        ge=0.0,
        le=1.0,
        description="Overall recognition confidence (0.0–1.0).",
    )
    words: list[WordResult] = Field(
        default_factory=list,
        description="Word-level recognition results.",
    )
    symbols_detected: list[SymbolResult] = Field(
        default_factory=list,
        description="Detected non-text symbols.",
    )
    low_confidence_regions: list[BBox] = Field(
        default_factory=list,
        description="Regions where confidence < 0.7.",
    )
    processing_time_ms: float = Field(
        description="Total processing time in milliseconds.",
    )
    review_report: Optional[ReviewReport] = Field(
        default=None,
        description="QA report automatically generated for low-confidence documents.",
    )
    sync_manifest: Optional[SyncManifest] = Field(
        default=None,
        description="Word-level audio synchronization manifest.",
    )


class ReviewReport(BaseModel):
    """Report highlighting regions of low confidence for human QA."""

    flagged_regions: list[BBox] = Field(
        default_factory=list,
        description="Bounding boxes of low-confidence regions.",
    )
    suggested_corrections: list[str] = Field(
        default_factory=list,
        description="Suggested spell-corrections for flagged words.",
    )
    confidence_summary: dict = Field(
        default_factory=dict,
        description="Summary statistics of word-level confidences.",
    )


class SyncWord(BaseModel):
    """A single word entry in the audio synchronization manifest."""
    
    text: str = Field(description="The recognized word text.")
    bbox_normalized: BBoxNormalized = Field(description="Normalized bounding box of the word.")
    estimated_start_ms: int = Field(description="Estimated start time in milliseconds.")
    estimated_end_ms: int = Field(description="Estimated end time in milliseconds.")


class SyncManifest(BaseModel):
    """Manifest for syncing OCR text to chanted audio."""
    
    total_words: int = Field(description="Total number of words.")
    estimated_duration_ms: int = Field(description="Total estimated audio duration in milliseconds.")
    words: list[SyncWord] = Field(description="List of synchronized words.")


class HealthResponse(BaseModel):
    """Response model for ``GET /health``."""

    status: str = Field(description="Service health status.")
    version: str = Field(description="API version string.")
    model_loaded: bool = Field(
        description="Whether the OCR model is loaded and ready.",
    )
