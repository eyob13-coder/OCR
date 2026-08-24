"""Tesseract-based OCR engine using pytesseract."""

from __future__ import annotations

import shutil

import pytesseract
from PIL import Image

from .base import EngineError, EngineResult, prepare_image


class TesseractEngine:
    name = "tesseract"

    def __init__(self, default_language: str = "amh") -> None:
        self._default_language = default_language

    def is_available(self) -> bool:
        return shutil.which("tesseract") is not None

    def recognize(self, image: Image.Image, language: str) -> EngineResult:
        if not self.is_available():
            raise EngineError("Tesseract binary is not installed on this host")
        lang = language or self._default_language
        try:
            text = pytesseract.image_to_string(prepare_image(image), lang=lang)
        except pytesseract.TesseractError as exc:
            raise EngineError(f"Tesseract failed: {exc}") from exc
        return EngineResult(text=text.strip(), engine=self.name, language=lang)
