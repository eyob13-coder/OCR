"""Stub recognizer for Saint Yared hymn notation symbols.

# TODO(PR-06): Replace this stub with a trained Yared notation
# recognition model. The full implementation should:
#   1. Accept a cropped notation region as input.
#   2. Detect individual Yared symbols (ge'ez, 'ezel, araray, etc.).
#   3. Return structured results with symbol labels, bounding boxes,
#      and confidence scores.
#   4. Support the full Saint Yared musical notation vocabulary.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class NotationRecognizer:
    """Placeholder recognizer for Saint Yared hymn notation.

    This is a **stub** implementation that returns a default placeholder
    result for any input. It exists so the routing pipeline is fully
    wired end-to-end, ready for the real model in PR-06.

    # TODO(PR-06): Replace with trained notation recognition model.
    """

    def __init__(self) -> None:
        logger.info(
            "NotationRecognizer stub loaded. "
            "Full implementation planned for PR-06."
        )

    def recognize(self, image_region: np.ndarray) -> dict[str, Any]:
        """Recognize notation symbols in a cropped region.

        # TODO(PR-06): Implement real notation recognition.

        Parameters
        ----------
        image_region : np.ndarray
            Cropped image region containing Yared notation (H, W, C).

        Returns
        -------
        dict
            Placeholder recognition result.
        """
        return {
            "type": "yared_symbol",
            "label": "unknown",
            "confidence": 0.0,
        }
