"""Greedy CTC decoding of model output into text.

Importable without torch; ``torch`` is required only when decoding tensors.
"""

from __future__ import annotations

from .charset import BLANK_INDEX


def greedy_ctc_decode(log_probs, charset: list[str]) -> list[str]:
    """Decode (T, B, C) log-probability tensor into one string per batch item."""
    import torch

    with torch.no_grad():
        indices = log_probs.argmax(dim=2).transpose(0, 1).tolist()  # (B, T)
    decoded: list[str] = []
    for row in indices:
        chars: list[str] = []
        previous = BLANK_INDEX
        for index in row:
            if index != previous and index != BLANK_INDEX:
                if index <= len(charset):
                    chars.append(charset[index - 1])
            previous = index
        decoded.append("".join(chars))
    return decoded


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Standard CER via Levenshtein distance at character level."""
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return min(1.0, _levenshtein(reference, hypothesis) / len(reference))


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost))
        previous = current
    return previous[-1]
