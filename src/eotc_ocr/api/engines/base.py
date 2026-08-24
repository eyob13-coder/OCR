"""OCR engine abstraction shared by Tesseract and future trained models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from PIL import Image


class EngineError(RuntimeError):
    """Raised when an engine cannot process an image."""


@dataclass(frozen=True)
class EngineResult:
    text: str
    engine: str
    language: str


class OcrEngine(Protocol):
    name: str

    def is_available(self) -> bool: ...

    def recognize(self, image: Image.Image, language: str) -> EngineResult: ...


def prepare_image(image: Image.Image) -> Image.Image:
    """Normalize any uploaded image to RGB for recognition."""
    if image.mode == "RGB":
        return image
    if image.mode == "RGBA":
        background = Image.new("RGB", image.size, (255, 255, 255))
        background.paste(image, mask=image.split()[3])
        return background
    return image.convert("RGB")
