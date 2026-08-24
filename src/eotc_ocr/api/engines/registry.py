"""Engine registry: resolves which OCR engine handles a request."""

from __future__ import annotations

from .base import EngineError, OcrEngine
from .tesseract_engine import TesseractEngine


class EngineRegistry:
    def __init__(self) -> None:
        self._engines: dict[str, OcrEngine] = {}

    def register(self, engine: OcrEngine) -> None:
        self._engines[engine.name] = engine

    def names(self) -> list[str]:
        return sorted(self._engines)

    def statuses(self) -> list[OcrEngine]:
        return [self._engines[name] for name in sorted(self._engines)]

    def get(self, name: str | None) -> OcrEngine:
        """Resolve an engine by name; ``auto``/None picks the best available."""
        if name in (None, "auto"):
            for preferred in ("eotc-model", "tesseract"):
                engine = self._engines.get(preferred)
                if engine is not None and engine.is_available():
                    return engine
            raise EngineError(
                "No OCR engine available on this host. "
                "Install tesseract-ocr (with the amh language pack)."
            )
        engine = self._engines.get(name)
        if engine is None:
            raise EngineError(
                f"Unknown engine '{name}'. Available: {', '.join(self.names())}"
            )
        if not engine.is_available():
            raise EngineError(f"Engine '{name}' is not available on this host")
        return engine


def build_default_registry(tesseract_language: str, model_path: str | None) -> EngineRegistry:
    registry = EngineRegistry()
    tesseract = TesseractEngine(default_language=tesseract_language)
    if tesseract.is_available():
        registry.register(tesseract)
    else:
        # Register anyway so /healthz can report it as unavailable.
        registry.register(tesseract)
    if model_path:
        from .eotc_model_engine import EotcModelEngine

        registry.register(EotcModelEngine(model_path))
    return registry
