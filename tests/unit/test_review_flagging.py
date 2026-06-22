from __future__ import annotations

from utils.review_flagging import generate_review_report


def test_review_flagging_low_confidence():
    """Test that low confidence words are correctly flagged in the ReviewReport."""
    mock_ocr_result = {
        "text": "በስመ አብ",
        "confidence": 0.5,
        "words": [
            {
                "text": "በስመ",
                "confidence": 0.95,
                "bbox": {"x": 10, "y": 10, "w": 40, "h": 20}
            },
            {
                "text": "አብ",
                "confidence": 0.45,  # Below threshold
                "bbox": {"x": 60, "y": 10, "w": 30, "h": 20}
            }
        ],
        "symbols": []
    }
    
    # threshold defaults to 0.8
    report = generate_review_report(mock_ocr_result, threshold=0.8)
    
    assert len(report.flagged_regions) == 1
    assert report.flagged_regions[0].x == 60
    assert report.confidence_summary["min"] == 0.45
    assert report.confidence_summary["max"] == 0.95
    assert report.confidence_summary["average"] == 0.7


def test_review_flagging_high_confidence():
    """Test that high confidence words result in an empty flagged_regions list."""
    mock_ocr_result = {
        "text": "በስመ አብ",
        "confidence": 0.95,
        "words": [
            {
                "text": "በስመ",
                "confidence": 0.95,
                "bbox": {"x": 10, "y": 10, "w": 40, "h": 20}
            },
            {
                "text": "አብ",
                "confidence": 0.92,
                "bbox": {"x": 60, "y": 10, "w": 30, "h": 20}
            }
        ],
        "symbols": []
    }
    
    report = generate_review_report(mock_ocr_result, threshold=0.8)
    
    assert len(report.flagged_regions) == 0
    assert report.confidence_summary["min"] == 0.92
