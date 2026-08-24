"""Trained-model (CRNN + CTC) OCR engine used when model weights are configured.

Requires ``torch`` and the project's recognition module; only registered when
``EOTC_OCR_MODEL_PATH`` points at a trained checkpoint.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from ..recognition.infer import load_model, recognize_image
from .base import EngineError, EngineResult


class EotcModelEngine:
    name = "eotc-model"

    def __init__(self, model_path: str | Path) -> None:
        self._model_path = Path(model_path)
        self._loaded = False

    def is_available(self) -> bool:
        try:
            import torch  # noqa: F401
        except ImportError:
            return False
        return self._model_path.exists()

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            load_model(self._model_path)
            self._loaded = True

    def recognize(self, image: Image.Image, language: str) -> EngineResult:
        try:
            self._ensure_loaded()
            text = recognize_image(image)
        except FileNotFoundError as exc:
            raise EngineError(f"Model checkpoint not found: {exc}") from exc
        except ImportError as exc:
            raise EngineError(f"torch not installed on this host: {exc}") from exc
        return EngineResult(text=text.strip(), engine=self.name, language="amh")
