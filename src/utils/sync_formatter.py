"""Audio synchronization utilities for OCR output."""

import logging
from typing import Any

from api.models import BBoxNormalized, SyncManifest, SyncWord

logger = logging.getLogger(__name__)


def format_for_sync(ocr_output: dict[str, Any], audio_duration_ms: int) -> SyncManifest:
    """Format OCR output into an audio synchronization manifest."""
    words_data = ocr_output.get("words", [])
    
    total_words = len(words_data)
    if total_words == 0:
        return SyncManifest(
            total_words=0,
            estimated_duration_ms=audio_duration_ms,
            words=[]
        )
        
    # Calculate total length of all words to distribute duration proportionally
    total_chars = sum(len(w.get("text", "")) for w in words_data)
    
    # If all words are somehow empty, distribute evenly
    if total_chars == 0:
        total_chars = total_words
        chars_per_word = [1 for _ in words_data]
    else:
        chars_per_word = [len(w.get("text", "")) for w in words_data]
        
    sync_words = []
    current_ms = 0
    
    for i, word in enumerate(words_data):
        text = word.get("text", "")
        # Calculate duration for this word based on character length
        char_count = chars_per_word[i]
        
        word_duration_ms = int(audio_duration_ms * (char_count / max(total_chars, 1)))
        
        # Ensure the last word exactly reaches audio_duration_ms to avoid rounding errors
        if i == total_words - 1:
            estimated_end_ms = audio_duration_ms
        else:
            estimated_end_ms = current_ms + word_duration_ms
            
        bbox_norm_data = word.get("bbox_normalized", {})
        if not bbox_norm_data:
            bbox_norm_data = {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0}
            
        sync_words.append(SyncWord(
            text=text,
            bbox_normalized=BBoxNormalized(
                x=bbox_norm_data.get("x", 0.0),
                y=bbox_norm_data.get("y", 0.0),
                w=bbox_norm_data.get("w", 0.0),
                h=bbox_norm_data.get("h", 0.0)
            ),
            estimated_start_ms=current_ms,
            estimated_end_ms=estimated_end_ms
        ))
        
        current_ms = estimated_end_ms
        
    return SyncManifest(
        total_words=total_words,
        estimated_duration_ms=audio_duration_ms,
        words=sync_words
    )


def _ms_to_vtt_time(ms: int) -> str:
    """Convert milliseconds to WebVTT timestamp format (HH:MM:SS.mmm)."""
    seconds, milliseconds = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def write_vtt(manifest: SyncManifest, output_path: str) -> None:
    """Write a SyncManifest to a WebVTT file."""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("WEBVTT\n\n")
        
        for i, word in enumerate(manifest.words):
            start_time = _ms_to_vtt_time(word.estimated_start_ms)
            end_time = _ms_to_vtt_time(word.estimated_end_ms)
            
            f.write(f"{i+1}\n")
            f.write(f"{start_time} --> {end_time}\n")
            f.write(f"{word.text}\n\n")
