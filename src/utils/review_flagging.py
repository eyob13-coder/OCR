from __future__ import annotations

from typing import Any

from api.models import BBox, ReviewReport


def generate_review_report(ocr_result: dict[str, Any], threshold: float = 0.8) -> ReviewReport:
    """
    Analyze OCR output and generate a QA review report.
    
    Parameters
    ----------
    ocr_result : dict
        The raw output dictionary from OCREngine.predict()
    threshold : float
        Overall threshold triggering the report. Used for flagging words.
        
    Returns
    -------
    ReviewReport
    """
    words = ocr_result.get("words", [])
    
    flagged_regions = []
    confidences = []
    
    for w in words:
        conf = w.get("confidence", 1.0)
        confidences.append(conf)
        if conf < threshold:
            bbox = w.get("bbox", {})
            flagged_regions.append(BBox(**bbox))
            
    summary = {}
    if confidences:
        summary["min"] = round(min(confidences), 4)
        summary["max"] = round(max(confidences), 4)
        summary["average"] = round(sum(confidences) / len(confidences), 4)
    else:
        summary = {"min": 0.0, "max": 0.0, "average": 0.0}
        
    return ReviewReport(
        flagged_regions=flagged_regions,
        suggested_corrections=[],  # Future PR: spell checker integration
        confidence_summary=summary
    )
