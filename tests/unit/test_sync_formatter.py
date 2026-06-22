from __future__ import annotations

import os
import tempfile

from api.models import BBoxNormalized, SyncManifest, SyncWord
from utils.sync_formatter import _ms_to_vtt_time, format_for_sync, write_vtt


def test_format_for_sync():
    """Verify that word durations are correctly weighted by character count."""
    ocr_output = {
        "words": [
            {"text": "ቃል", "bbox_normalized": {"x": 0.1, "y": 0.1, "w": 0.1, "h": 0.1}},
            {"text": "በስመ", "bbox_normalized": {"x": 0.2, "y": 0.1, "w": 0.2, "h": 0.1}},
            {"text": "አብ", "bbox_normalized": {"x": 0.4, "y": 0.1, "w": 0.1, "h": 0.1}},
        ]
    }
    
    # word 1 (ቃል): 2 chars
    # word 2 (በስመ): 3 chars
    # word 3 (አብ): 2 chars
    # total chars: 7
    
    # Total duration = 7000 ms
    manifest = format_for_sync(ocr_output, 7000)
    
    assert manifest.total_words == 3
    assert manifest.estimated_duration_ms == 7000
    assert len(manifest.words) == 3
    
    # Word 1: 2/7 * 7000 = 2000 ms
    assert manifest.words[0].estimated_start_ms == 0
    assert manifest.words[0].estimated_end_ms == 2000
    
    # Word 2: 3/7 * 7000 = 3000 ms
    assert manifest.words[1].estimated_start_ms == 2000
    assert manifest.words[1].estimated_end_ms == 5000
    
    # Word 3: 2/7 * 7000 = 2000 ms
    assert manifest.words[2].estimated_start_ms == 5000
    assert manifest.words[2].estimated_end_ms == 7000
    
    assert manifest.words[0].bbox_normalized.x == 0.1


def test_ms_to_vtt_time():
    """Verify timestamp formatting for WebVTT."""
    assert _ms_to_vtt_time(0) == "00:00:00.000"
    assert _ms_to_vtt_time(3000) == "00:00:03.000"
    assert _ms_to_vtt_time(61500) == "00:01:01.500"
    assert _ms_to_vtt_time(3661500) == "01:01:01.500"


def test_write_vtt():
    """Verify that the WebVTT file writes correctly."""
    manifest = SyncManifest(
        total_words=2,
        estimated_duration_ms=6000,
        words=[
            SyncWord(
                text="ቃል", 
                bbox_normalized=BBoxNormalized(x=0.0, y=0.0, w=0.0, h=0.0),
                estimated_start_ms=0, 
                estimated_end_ms=3000
            ),
            SyncWord(
                text="አብ", 
                bbox_normalized=BBoxNormalized(x=0.0, y=0.0, w=0.0, h=0.0),
                estimated_start_ms=3000, 
                estimated_end_ms=6000
            ),
        ]
    )
    
    with tempfile.TemporaryDirectory() as tmpdir:
        vtt_path = os.path.join(tmpdir, "sync.vtt")
        write_vtt(manifest, vtt_path)
        
        with open(vtt_path, "r", encoding="utf-8") as f:
            content = f.read()
            
        assert "WEBVTT" in content
        assert "00:00:00.000 --> 00:00:03.000" in content
        assert "00:00:03.000 --> 00:00:06.000" in content
        assert "ቃል" in content
        assert "አብ" in content
