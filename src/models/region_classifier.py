"""Region pre-classifier for Ethiopian Orthodox manuscripts.

Determines whether a manuscript page region contains regular Ge'ez/Amharic
text or Saint Yared hymn notation symbols, enabling routing to the correct
recognition head.

Uses MobileNetV3-Small as a lightweight backbone. When no trained checkpoint
is available, the classifier gracefully falls back to RegionType.UNKNOWN so
the pipeline continues to function.
"""

from __future__ import annotations

import enum
import logging
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class RegionType(enum.Enum):
    """Classification result for a manuscript page region."""

    TEXT = "text"
    YARED_NOTATION = "yared_notation"
    MIXED = "mixed"
    UNKNOWN = "unknown"


class RegionClassifier:
    """Lightweight CNN classifier for manuscript region routing.

    Wraps a MobileNetV3-Small backbone with a 4-class head fine-tuned
    for distinguishing text regions from Yared hymn notation.

    Parameters
    ----------
    checkpoint_path : str or Path or None
        Path to a trained ``.pt`` checkpoint. If None or the file does
        not exist, the classifier returns ``RegionType.UNKNOWN`` for
        all inputs (graceful degradation).
    device : str
        Compute device (``"cpu"`` or ``"cuda"``).
    """

    # Class-level constants for input preprocessing
    INPUT_SIZE = 224
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]

    # Maps class indices to RegionType
    _INDEX_TO_TYPE = {
        0: RegionType.TEXT,
        1: RegionType.YARED_NOTATION,
        2: RegionType.MIXED,
        3: RegionType.UNKNOWN,
    }

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        device: str = "cpu",
    ) -> None:
        self.device = device
        self._model = None
        self._ready = False

        if checkpoint_path is not None:
            checkpoint_path = Path(checkpoint_path)

        self._load_model(checkpoint_path)

    def _load_model(self, checkpoint_path: Optional[Path]) -> None:
        """Attempt to load the MobileNetV3-Small model with trained weights."""
        try:
            import torch
            import torchvision.models as models

            model = models.mobilenet_v3_small(weights=None)

            # Replace final classifier: 576 -> 4 classes
            in_features = model.classifier[-1].in_features
            model.classifier[-1] = torch.nn.Linear(in_features, 4)

            if checkpoint_path is not None and checkpoint_path.exists():
                state_dict = torch.load(
                    checkpoint_path, map_location=self.device, weights_only=True
                )
                model.load_state_dict(state_dict)
                logger.info("Region classifier loaded from %s", checkpoint_path)
            else:
                logger.warning(
                    "No region classifier checkpoint found at %s — "
                    "falling back to UNKNOWN for all regions.",
                    checkpoint_path,
                )

            model.to(self.device)
            model.eval()
            self._model = model
            self._ready = True

        except ImportError:
            logger.warning(
                "PyTorch is not installed. Region classifier disabled. "
                "Install with: pip install 'eotc-ocr[ml]'"
            )
            self._ready = False

    @property
    def is_ready(self) -> bool:
        """Whether the classifier model is loaded and operational."""
        return self._ready

    def _preprocess(self, image_region: np.ndarray) -> "torch.Tensor":
        """Resize, normalize, and convert a numpy image to a torch tensor.

        Parameters
        ----------
        image_region : np.ndarray
            Input image (H, W, C) in RGB uint8 format.

        Returns
        -------
        torch.Tensor
            Preprocessed tensor of shape (1, 3, 224, 224).
        """
        import torch
        from PIL import Image

        # Convert numpy to PIL for reliable resizing
        if image_region.ndim == 2:
            pil_img = Image.fromarray(image_region).convert("RGB")
        else:
            pil_img = Image.fromarray(image_region)

        pil_img = pil_img.resize(
            (self.INPUT_SIZE, self.INPUT_SIZE), Image.BILINEAR
        )

        # To float tensor [0, 1]
        arr = np.array(pil_img, dtype=np.float32) / 255.0

        # Normalize with ImageNet statistics
        for c in range(3):
            arr[:, :, c] = (arr[:, :, c] - self.MEAN[c]) / self.STD[c]

        # HWC -> CHW, add batch dimension
        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
        return tensor.to(self.device)

    def classify(self, image_region: np.ndarray) -> RegionType:
        """Classify a manuscript page region.

        Parameters
        ----------
        image_region : np.ndarray
            Cropped image region (H, W, C) in RGB or grayscale.

        Returns
        -------
        RegionType
            The predicted region classification.
        """
        if not self._ready or self._model is None:
            return RegionType.UNKNOWN

        try:
            import torch

            tensor = self._preprocess(image_region)
            with torch.no_grad():
                logits = self._model(tensor)
                pred_idx = int(torch.argmax(logits, dim=1).item())

            return self._INDEX_TO_TYPE.get(pred_idx, RegionType.UNKNOWN)

        except Exception as exc:
            logger.warning("Region classification failed: %s", exc)
            return RegionType.UNKNOWN
