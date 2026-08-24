"""Tests for the OCR HTTP API using a fake engine and temp database."""

from __future__ import annotations

import io
import os

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from eotc_ocr.api.config import ApiSettings
from eotc_ocr.api.engines.base import EngineResult, prepare_image
from eotc_ocr.api.main import create_app


class FakeEngine:
    name = "fake"

    def __init__(self) -> None:
        self.calls = 0

    def is_available(self) -> bool:
        return True

    def recognize(self, image, language: str) -> EngineResult:
        self.calls += 1
        return EngineResult(text="ዘኮነ ሰብአ", engine=self.name, language=language)


@pytest.fixture()
def client(tmp_path):
    settings = ApiSettings(
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        rate_limit_daily=3,
        rate_limit_hourly=2,
        max_upload_mb=1,
        tesseract_lang="amh",
        model_path=None,
        allowed_origins=[],
    )
    app = create_app(settings)
    fake = FakeEngine()
    app.state.engines.register(fake)
    app.state._fake_engine = fake
    with TestClient(app) as test_client:
        yield test_client


def _png_bytes(color=(255, 255, 255), size=(40, 20)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def _signup(client) -> dict:
    response = client.post(
        "/v1/auth/signup",
        json={"email": "abba@example.com", "password": "secret-pass-123"},
    )
    assert response.status_code == 201, response.text
    return response.json()


def _auth_headers(client) -> dict:
    return {"X-API-Key": _signup(client)["api_key"]}


def test_healthz_reports_engines(client):
    response = client.get("/healthz")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    names = {engine["name"] for engine in body["engines"]}
    assert {"tesseract", "fake"} <= names


def test_signup_returns_key_once_and_login_rotates(client):
    signup = client.post(
        "/v1/auth/signup",
        json={"email": "user@example.com", "password": "secret-pass-123"},
    )
    assert signup.status_code == 201
    first_key = signup.json()["api_key"]
    assert first_key.startswith("eotc_live_")

    duplicate = client.post(
        "/v1/auth/signup",
        json={"email": "user@example.com", "password": "secret-pass-123"},
    )
    assert duplicate.status_code == 409

    login = client.post(
        "/v1/auth/login",
        json={"email": "user@example.com", "password": "wrong-password"},
    )
    assert login.status_code == 401

    login = client.post(
        "/v1/auth/login",
        json={"email": "user@example.com", "password": "secret-pass-123"},
    )
    assert login.status_code == 200
    second_key = login.json()["api_key"]
    assert second_key != first_key

    old_key = client.get("/v1/me", headers={"X-API-Key": first_key})
    assert old_key.status_code == 401


def test_ocr_requires_api_key(client):
    response = client.post("/v1/ocr", files={"file": ("page.png", _png_bytes(), "image/png")})
    assert response.status_code == 401


def test_ocr_round_trip(client):
    headers = _auth_headers(client)
    response = client.post(
        "/v1/ocr",
        headers=headers,
        files={"file": ("page.png", _png_bytes(), "image/png")},
        data={"engine": "fake", "language": "amh"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["text"] == "ዘኮነ ሰብአ"
    assert body["engine"] == "fake"
    assert body["remaining_today"] == 2

    me = client.get("/v1/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["usage"]["last_hour"] == 1


def test_ocr_rejects_bad_content_type(client):
    headers = _auth_headers(client)
    response = client.post(
        "/v1/ocr",
        headers=headers,
        files={"file": ("page.txt", b"not an image", "text/plain")},
        data={"engine": "fake"},
    )
    assert response.status_code == 415


def test_ocr_rejects_corrupt_image(client):
    headers = _auth_headers(client)
    response = client.post(
        "/v1/ocr",
        headers=headers,
        files={"file": ("page.png", b"\x89PNG corrupt", "image/png")},
        data={"engine": "fake"},
    )
    assert response.status_code == 400


def test_rate_limit_enforced(client):
    headers = _auth_headers(client)
    for expected_remaining in (2, 1):
        response = client.post(
            "/v1/ocr",
            headers=headers,
            files={"file": ("page.png", _png_bytes(), "image/png")},
            data={"engine": "fake"},
        )
        assert response.status_code == 200
        assert response.json()["remaining_today"] == expected_remaining
    blocked = client.post(
        "/v1/ocr",
        headers=headers,
        files={"file": ("page.png", _png_bytes(), "image/png")},
        data={"engine": "fake"},
    )
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) > 0


def test_unknown_engine_rejected(client):
    headers = _auth_headers(client)
    response = client.post(
        "/v1/ocr",
        headers=headers,
        files={"file": ("page.png", _png_bytes(), "image/png")},
        data={"engine": "does-not-exist"},
    )
    assert response.status_code == 400


def test_prepare_image_handles_alpha():
    image = Image.new("RGBA", (10, 10), (10, 20, 30, 128))
    prepared = prepare_image(image)
    assert prepared.mode == "RGB"
