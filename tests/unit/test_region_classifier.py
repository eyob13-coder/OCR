from __future__ import annotations

import numpy as np

from models.region_classifier import RegionClassifier, RegionType
from models.notation_recognizer import NotationRecognizer


def test_region_classifier_fallback():
    """Test that the classifier gracefully falls back to UNKNOWN when no checkpoint exists."""
    # Initialize without a checkpoint
    classifier = RegionClassifier(checkpoint_path=None, device="cpu")
    
    # Create a dummy image region (e.g., 64x128 RGB)
    dummy_region = np.zeros((64, 128, 3), dtype=np.uint8)
    
    # It should return UNKNOWN since no model is loaded
    result = classifier.classify(dummy_region)
    assert result == RegionType.UNKNOWN
    assert not classifier.is_ready


def test_notation_recognizer_stub():
    """Test that the NotationRecognizer stub returns the expected placeholder dictionary."""
    recognizer = NotationRecognizer()
    
    dummy_region = np.zeros((64, 64, 3), dtype=np.uint8)
    result = recognizer.recognize(dummy_region)
    
    assert isinstance(result, dict)
    assert result["type"] == "yared_symbol"
    assert result["label"] == "unknown"
    assert result["confidence"] == 0.0
