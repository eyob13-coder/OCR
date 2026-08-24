"""Character set handling for CTC models."""

from __future__ import annotations

import json
from pathlib import Path

# Index 0 is reserved for the CTC blank symbol.
BLANK_INDEX = 0


def build_charset(texts: list[str]) -> list[str]:
    """Deterministically ordered unique characters across all texts."""
    seen: set[str] = set()
    for text in texts:
        seen.update(text)
    return sorted(seen)


def char_to_index(charset: list[str]) -> dict[str, int]:
    return {char: index + 1 for index, char in enumerate(charset)}


def num_classes(charset: list[str]) -> int:
    """Classes = characters + blank."""
    return len(charset) + 1


def save_charset(path: str | Path, charset: list[str]) -> None:
    Path(path).write_text(
        json.dumps({"version": 1, "blank_index": BLANK_INDEX, "chars": charset}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_charset(path: str | Path) -> list[str]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if int(data.get("blank_index", BLANK_INDEX)) != BLANK_INDEX:
        raise ValueError("Unsupported charset layout: blank_index must be 0")
    return list(data["chars"])
