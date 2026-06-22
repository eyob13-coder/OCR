"""OCR model interfaces for Ethiopian Orthodox manuscript recognition."""

from models.region_classifier import RegionClassifier, RegionType
from models.notation_recognizer import NotationRecognizer

__all__ = ["RegionClassifier", "RegionType", "NotationRecognizer"]
