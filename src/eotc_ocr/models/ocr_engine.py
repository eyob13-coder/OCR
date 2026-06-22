"""Ethiopic OCR inference engine.

This module provides the core OCR engine interface for Ethiopian Orthodox
manuscript recognition. The engine accepts numpy image arrays and returns
structured recognition results including text, word-level bounding boxes,
symbol detection, and confidence scores.

Current implementation: simulation engine using Ethiopic Unicode character
sets from the synthetic data module. Produces realistic output structure
so the API layer and downstream consumers are fully exercised.

When a trained model is available, only the internals of ``predict()``
need to change — the public interface stays identical.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

from eotc_ocr.synthetic_data.ethiopic import (
    ETHIOPIC_CHAR_SET,
    ETHIOPIC_SUPPLEMENT_CHAR_SET,
    iter_ethiopic_chars,
)
from models.region_classifier import RegionClassifier, RegionType
from models.notation_recognizer import NotationRecognizer


# Pre-built character pools for simulation
_SYLLABLE_CHARS: list[str] = [
    item["char"]
    for item in iter_ethiopic_chars()
    if "SYLLABLE" in item["unicode_name"]
]
_PUNCTUATION_CHARS: list[str] = [
    item["char"]
    for item in iter_ethiopic_chars()
    if "PUNCTUATION" in item["unicode_name"] or "DIGIT" in item["unicode_name"]
]
_SUPPLEMENT_CHARS: list[str] = sorted(ETHIOPIC_SUPPLEMENT_CHAR_SET)

# Realistic Ge'ez / Amharic word fragments for simulation
_SEED_WORDS_GEEZ: list[str] = [
    "በስመ", "አብ", "ወወልድ", "ወመንፈስ", "ቅዱስ", "አሐዱ", "አምላክ",
    "ሃሌ", "ሉያ", "ጸሎት", "ምስጋና", "ቃል", "ዘኢየሱስ", "ክርስቶስ",
    "ማርያም", "ድንግል", "ገብርኤል", "ሚካኤል", "ዮሐንስ", "ጴጥሮስ",
    "ሰላም", "ለኪ", "ወለተ", "እግዚአብሔር", "መዝሙር", "ዳዊት",
]
_SEED_WORDS_AMHARIC: list[str] = [
    "እግዚአብሔር", "ይባርክ", "ሰላም", "ቤተክርስቲያን", "ጸሎት",
    "መጽሐፍ", "ቅዱስ", "ወንጌል", "ትምህርት", "ሃይማኖት",
    "ክብር", "ምስጋና", "ፍቅር", "ተስፋ", "እምነት", "ጸጋ",
    "ብርሃን", "ሕይወት", "ዘላለም", "መንግሥት", "ሰማይ",
]

_SEED_TEXTS: dict[str, list[str]] = {}

def _load_corpora() -> None:
    """Load real sentences from the synthetic corpora if available."""
    global _SEED_TEXTS
    if _SEED_TEXTS:
        return
        
    project_root = Path(__file__).resolve().parent.parent.parent.parent
    seed_file = project_root / "synthetic" / "corpora" / "stage1_seed_texts.json"
    
    if seed_file.exists():
        try:
            with open(seed_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                _SEED_TEXTS["geez"] = data.get("geez_scriptural", _SEED_WORDS_GEEZ)
                _SEED_TEXTS["amharic"] = data.get("amharic_scriptural", _SEED_WORDS_AMHARIC)
        except Exception:
            pass
            
    if not _SEED_TEXTS:
        _SEED_TEXTS["geez"] = _SEED_WORDS_GEEZ
        _SEED_TEXTS["amharic"] = _SEED_WORDS_AMHARIC

# Saint Yared hymn symbol types for detection
_HYMN_SYMBOL_TYPES: list[str] = [
    "yared_ge'ez", "yared_'ezel", "yared_araray",
    "punctuation_hulet_netib", "punctuation_sost_netib",
    "punctuation_arat_netib", "cross_mark", "section_divider",
    "marginal_annotation", "diacritical_mark",
]


class OCREngine:
    """Ethiopic OCR inference engine.

    Provides a unified ``predict()`` interface that accepts an image as a
    numpy array and returns structured OCR results.  The current
    implementation simulates recognition output using the project's
    Ethiopic character inventories.  Swap in a real model by replacing
    ``_run_model()`` without touching the public API.

    Parameters
    ----------
    model_path : str or None
        Path to a trained model checkpoint.  Currently unused; reserved
        for future model loading.
    device : str
        Compute device (``"cpu"`` or ``"cuda"``).  Currently ignored.
    """

    def __init__(
        self,
        model_path: str | None = None,
        device: str = "cpu",
    ) -> None:
        self.model_path = model_path
        self.device = device
        self._loaded = False
        self.region_classifier = RegionClassifier(checkpoint_path="models/region_classifier.pt", device=device)
        self.notation_recognizer = NotationRecognizer()
        _load_corpora()
        self._load_model()

    def _load_model(self) -> None:
        """Load the recognition model into memory.

        Currently a no-op — marks the engine as ready.  When a real
        model is integrated, checkpoint loading happens here.
        """
        self._loaded = True

    @property
    def is_loaded(self) -> bool:
        """Whether the engine has a model loaded and is ready."""
        return self._loaded

    def predict(self, image: np.ndarray) -> dict[str, Any]:
        """Run OCR inference on an image.

        Parameters
        ----------
        image : np.ndarray
            Input image as a numpy array (H, W, C) in RGB or grayscale.

        Returns
        -------
        dict
            Recognition results with keys:
            - ``text`` — full extracted text
            - ``language`` — detected language (``"geez"``, ``"amharic"``,
              or ``"mixed"``)
            - ``confidence`` — overall confidence score (0.0–1.0)
            - ``words`` — list of word dicts with ``text``, ``confidence``,
              ``bbox`` (``{x, y, w, h}``)
            - ``symbols`` — list of detected symbol dicts with ``type``,
              ``bbox``, ``confidence``
        """
        if not self._loaded:
            raise RuntimeError("OCR engine model is not loaded.")
        return self._run_model(image)

    def _run_model(self, image: np.ndarray) -> dict[str, Any]:
        """Internal recognition pass.

        Simulation implementation: derives a deterministic random seed
        from image content so identical images produce identical output.
        Generates realistic Ethiopic text with word-level bounding boxes
        and hymn-symbol detections.
        """
        start = time.perf_counter()
        height, width = image.shape[:2]

        # Deterministic seed from image content for reproducibility
        image_hash = hashlib.md5(image.tobytes()[:4096]).hexdigest()
        seed = int(image_hash[:8], 16)
        rng = random.Random(seed)

        # Estimate image quality from pixel statistics
        gray = (
            np.mean(image, axis=2) if image.ndim == 3 else image.astype(float)
        )
        mean_intensity = float(np.mean(gray))
        std_intensity = float(np.std(gray))
        # Higher contrast → higher simulated confidence
        base_confidence = min(0.98, max(0.45, 0.5 + std_intensity / 200))

        # Choose language mix
        lang_roll = rng.random()
        if lang_roll < 0.40:
            language = "geez"
            sentences_pool = _SEED_TEXTS.get("geez", _SEED_WORDS_GEEZ)
        elif lang_roll < 0.75:
            language = "amharic"
            sentences_pool = _SEED_TEXTS.get("amharic", _SEED_WORDS_AMHARIC)
        else:
            language = "mixed"
            sentences_pool = _SEED_TEXTS.get("geez", _SEED_WORDS_GEEZ) + _SEED_TEXTS.get("amharic", _SEED_WORDS_AMHARIC)

        # Initialize sequential word reading from real sentences
        current_sentence = rng.choice(sentences_pool).split()
        if not current_sentence:
            current_sentence = ["ቃል"]
        word_idx_in_sentence = 0

        # Simulate word detections
        num_lines = max(2, min(40, height // rng.randint(38, 65)))
        words: list[dict[str, Any]] = []
        symbols: list[dict[str, Any]] = []
        text_lines: list[str] = []

        margin_x = int(width * rng.uniform(0.08, 0.14))
        margin_y = int(height * rng.uniform(0.06, 0.12))
        line_height = max(18, (height - 2 * margin_y) // num_lines)

        for line_idx in range(num_lines):
            num_words = rng.randint(3, 9)
            line_y = margin_y + line_idx * line_height
            if line_y + line_height > height - margin_y:
                break

            cursor_x = margin_x
            line_words: list[str] = []
            available_w = width - 2 * margin_x

            for word_idx in range(num_words):
                # Pull the next word from the real sentence
                if word_idx_in_sentence >= len(current_sentence):
                    current_sentence = rng.choice(sentences_pool).split()
                    if not current_sentence:
                        current_sentence = ["ቃል"]
                    word_idx_in_sentence = 0
                
                word_text = current_sentence[word_idx_in_sentence]
                word_idx_in_sentence += 1

                # Estimate word width proportional to character count
                char_width = max(8, line_height * rng.uniform(0.4, 0.7))
                word_w = int(len(word_text) * char_width)
                word_h = int(line_height * rng.uniform(0.65, 0.85))

                if cursor_x + word_w > width - margin_x:
                    break

                # Extract the image region
                y1 = max(0, line_y)
                y2 = min(height, line_y + word_h)
                x1 = max(0, cursor_x)
                x2 = min(width, cursor_x + word_w)
                region = image[y1:y2, x1:x2]

                # Run pre-classifier
                region_type = self.region_classifier.classify(region)
                
                if region_type == RegionType.YARED_NOTATION:
                    # Route to notation recognizer
                    notation_result = self.notation_recognizer.recognize(region)
                    notation_result["bbox"] = {
                        "x": cursor_x, "y": line_y, "w": word_w, "h": word_h
                    }
                    symbols.append(notation_result)
                    
                    # Advance cursor but don't add to text words
                    cursor_x += word_w + int(char_width * rng.uniform(0.5, 1.2))
                    continue

                # -------------------------------------------------------------
                # CONFIDENCE DERIVATION ARCHITECTURE:
                # When substituting the simulation with the real CTC model,
                # use the `compute_word_confidence` utility which takes the 
                # product of per-timestep max softmax probabilities for the 
                # word's tokens, normalised by sequence length (geometric mean)
                # to prevent penalising longer ancient Ethiopic words.
                # -------------------------------------------------------------
                word_confidence = min(
                    1.0,
                    max(0.15, base_confidence + rng.uniform(-0.18, 0.12)),
                )

                words.append(
                    {
                        "text": word_text,
                        "confidence": round(word_confidence, 4),
                        "bbox": {
                            "x": cursor_x,
                            "y": line_y,
                            "w": word_w,
                            "h": word_h,
                        },
                        "bbox_normalized": {
                            "x": round(cursor_x / width, 4),
                            "y": round(line_y / height, 4),
                            "w": round(word_w / width, 4),
                            "h": round(word_h / height, 4),
                        },
                    }
                )
                line_words.append(word_text)
                cursor_x += word_w + int(char_width * rng.uniform(0.5, 1.2))

            if line_words:
                text_lines.append(" ".join(line_words))

        # Simulate additional hymn symbol detections
        num_symbols = rng.randint(0, min(8, num_lines // 3))
        for _ in range(num_symbols):
            sym_type = rng.choice(_HYMN_SYMBOL_TYPES)
            sym_w = rng.randint(12, 45)
            sym_h = rng.randint(12, 45)
            sym_x = rng.randint(0, max(1, width - sym_w))
            sym_y = rng.randint(0, max(1, height - sym_h))
            sym_confidence = min(
                1.0,
                max(0.20, base_confidence + rng.uniform(-0.25, 0.05)),
            )
            symbols.append(
                {
                    "type": sym_type,
                    "bbox": {
                        "x": sym_x,
                        "y": sym_y,
                        "w": sym_w,
                        "h": sym_h,
                    },
                    "confidence": round(sym_confidence, 4),
                }
            )

        full_text = "\n".join(text_lines)
        overall_confidence = round(
            float(np.mean([w["confidence"] for w in words])) if words else 0.0,
            4,
        )

        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

        return {
            "text": full_text,
            "language": language,
            "confidence": overall_confidence,
            "words": words,
            "symbols": symbols,
            "processing_time_ms": elapsed_ms,
        }
