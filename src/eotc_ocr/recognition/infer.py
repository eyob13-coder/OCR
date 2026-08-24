"""Single-image inference with a trained CRNN checkpoint.

Importable without torch; ``torch`` is only needed to actually run a model.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

IMG_HEIGHT = 64

_STATE: dict = {"model": None, "charset": None}


def _pad_width(width: int, multiple: int = 8) -> int:
    remainder = width % multiple
    return width if remainder == 0 else width + (multiple - remainder)


def preprocess_line(image: Image.Image, img_height: int = IMG_HEIGHT) -> Image.Image:
    """Grayscale, scale to fixed height (aspect preserved), pad width to /8."""
    grayscale = image.convert("L")
    if grayscale.height != img_height:
        scale = img_height / grayscale.height
        target_width = max(8, round(grayscale.width * scale))
        grayscale = grayscale.resize((target_width, img_height), Image.LANCZOS)
    padded = Image.new("L", (_pad_width(grayscale.width), img_height), color=255)
    padded.paste(grayscale, (0, 0))
    return padded


def load_model(model_path: str | Path) -> None:
    """Load a checkpoint into the process-wide state (idempotent)."""
    import torch

    from .ctc_model import CRNN

    path = Path(model_path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    charset = list(checkpoint["charset"])
    model = CRNN(
        num_classes=len(charset) + 1,
        img_height=int(checkpoint.get("img_height", IMG_HEIGHT)),
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    _STATE["model"] = model
    _STATE["charset"] = charset


def is_loaded() -> bool:
    return _STATE["model"] is not None


def recognize_image(image: Image.Image, model_path: str | Path | None = None) -> str:
    """Recognize a single text-line image using the loaded checkpoint."""
    import torch

    if not is_loaded():
        if model_path is None:
            raise RuntimeError("No model loaded; call load_model() first")
        load_model(model_path)
    model = _STATE["model"]
    charset = _STATE["charset"]

    prepared = preprocess_line(image)
    array = torch.from_numpy(
        __import__("numpy").asarray(prepared, dtype="float32") / 255.0
    )
    tensor = array.view(1, 1, prepared.height, prepared.width)
    with torch.no_grad():
        log_probs = model(tensor)

    from .decode import greedy_ctc_decode

    return greedy_ctc_decode(log_probs, charset)[0]
