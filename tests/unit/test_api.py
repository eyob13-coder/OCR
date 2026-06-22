"""Tests for the FastAPI OCR microservice.

Covers:
- Health check returns 200 with correct schema
- Valid image upload returns 200 with full OCRResponse schema
- Base64 image via JSON returns 200
- Missing image returns 422
- Confidence values are within [0.0, 1.0]
- Symbols-only output filters words
- Text-only output omits boxes
"""

from __future__ import annotations

import base64
import io
import os

import numpy as np
import pytest
from PIL import Image

# Disable DB during tests
os.environ["EOTC_DB_ENABLED"] = "false"

from fastapi.testclient import TestClient

from api.main import app

@pytest.fixture
def client() -> TestClient:
    with TestClient(app) as c:
        yield c


def _make_test_png(width: int = 200, height: int = 300) -> bytes:
    """Create a minimal test PNG image in memory."""
    rng = np.random.RandomState(42)
    # Simulate a simple page: light background with dark noise
    arr = rng.randint(180, 240, (height, width, 3), dtype=np.uint8)
    # Add some dark "text" lines
    for y in range(40, height - 40, 30):
        arr[y : y + 12, 30 : width - 30] = rng.randint(
            10, 60, (12, width - 60, 3), dtype=np.uint8
        )
    image = Image.fromarray(arr, "RGB")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


# ── Health check ─────────────────────────────────────────────────────


def test_health_returns_200(client: TestClient) -> None:
    """GET /health should return 200 with status, version, model_loaded."""
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert "version" in data
    assert isinstance(data["model_loaded"], bool)


# ── Valid image upload ───────────────────────────────────────────────


def test_ocr_valid_image_returns_200(client: TestClient) -> None:
    """POST /ocr/process with a valid PNG should return 200 with full schema."""
    png = _make_test_png()
    resp = client.post(
        "/ocr/process",
        files={"file": ("test.png", png, "image/png")},
        data={"source_type": "manuscript", "requested_output": "text_with_boxes"},
    )
    assert resp.status_code == 200
    data = resp.json()

    # Top-level required fields
    assert "request_id" in data
    assert isinstance(data["extracted_text"], str)
    assert data["language"] in ("geez", "amharic", "mixed")
    assert 0.0 <= data["confidence_overall"] <= 1.0
    assert isinstance(data["words"], list)
    assert isinstance(data["symbols_detected"], list)
    assert isinstance(data["low_confidence_regions"], list)
    assert isinstance(data["processing_time_ms"], (int, float))
    assert data["processing_time_ms"] > 0

    # Word structure
    if data["words"]:
        word = data["words"][0]
        assert "text" in word
        assert "confidence" in word
        assert "bbox" in word
        bbox = word["bbox"]
        assert all(key in bbox for key in ("x", "y", "w", "h"))

    # Symbol structure
    if data["symbols_detected"]:
        sym = data["symbols_detected"][0]
        assert "type" in sym
        assert "confidence" in sym
        assert "bbox" in sym


#Base64 image via JSON


def test_ocr_base64_image_returns_200(client: TestClient) -> None:
    """POST /ocr/process/json with base64 image should return 200."""
    png = _make_test_png()
    b64 = base64.b64encode(png).decode("ascii")
    resp = client.post(
        "/ocr/process/json",
        json={
            "image_base64": b64,
            "source_type": "hymn_page",
            "requested_output": "text_with_boxes",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "request_id" in data
    assert isinstance(data["extracted_text"], str)
    assert len(data["extracted_text"]) > 0


# ── Missing image ────────────────────────────────────────────────────


def test_ocr_missing_image_returns_422(client: TestClient) -> None:
    """POST /ocr/process/json with no image data should return 422."""
    resp = client.post(
        "/ocr/process/json",
        json={
            "source_type": "manuscript",
            "requested_output": "text",
        },
    )
    assert resp.status_code == 422


# ── Confidence range validation ──────────────────────────────────────


def test_ocr_response_has_confidence_range(client: TestClient) -> None:
    """All confidence values in the response must be in [0.0, 1.0]."""
    png = _make_test_png(width=400, height=600)
    resp = client.post(
        "/ocr/process",
        files={"file": ("page.png", png, "image/png")},
        data={"source_type": "mixed", "requested_output": "text_with_boxes"},
    )
    assert resp.status_code == 200
    data = resp.json()

    assert 0.0 <= data["confidence_overall"] <= 1.0
    for word in data["words"]:
        assert 0.0 <= word["confidence"] <= 1.0, f"Word confidence out of range: {word}"
    for sym in data["symbols_detected"]:
        assert 0.0 <= sym["confidence"] <= 1.0, f"Symbol confidence out of range: {sym}"


# Output filtering


def test_symbols_only_omits_words(client: TestClient) -> None:
    """requested_output=symbols_only should return no words."""
    png = _make_test_png()
    b64 = base64.b64encode(png).decode("ascii")
    resp = client.post(
        "/ocr/process/json",
        json={
            "image_base64": b64,
            "source_type": "manuscript",
            "requested_output": "symbols_only",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["words"] == []


def test_text_only_omits_boxes_and_symbols(client: TestClient) -> None:
    """requested_output=text should return no words, symbols, or low-conf regions."""
    png = _make_test_png()
    b64 = base64.b64encode(png).decode("ascii")
    resp = client.post(
        "/ocr/process/json",
        json={
            "image_base64": b64,
            "source_type": "manuscript",
            "requested_output": "text",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["words"] == []
    assert data["symbols_detected"] == []
    assert data["low_confidence_regions"] == []
    # But text should still be present
    assert len(data["extracted_text"]) > 0


# ── Source type variants ─────────────────────────────────────────────


@pytest.mark.parametrize("source_type", ["manuscript", "hymn_page", "mixed"])
def test_all_source_types_accepted(source_type: str, client: TestClient) -> None:
    """All source_type enum values should be accepted without error."""
    png = _make_test_png()
    resp = client.post(
        "/ocr/process",
        files={"file": ("test.png", png, "image/png")},
        data={"source_type": source_type, "requested_output": "text"},
    )
    assert resp.status_code == 200
