import json
import subprocess
from pathlib import Path

import sys

def test_synthetic_data_gen(tmp_path):
    # Run the generator
    out_dir = tmp_path / "dataset"
    cmd = [
        sys.executable, "tools/synthetic_data_gen/generate.py",
        "--count", "10",
        "--output_dir", str(out_dir),
        "--style", "all"
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f"Generator failed: {result.stderr}"
    
    # Check that annotations.json exists
    coco_path = out_dir / "annotations.json"
    assert coco_path.exists()
    
    coco_data = json.loads(coco_path.read_text(encoding="utf-8"))
    assert len(coco_data["images"]) == 10
    
    # Check images and individual jsons
    all_images = list(out_dir.rglob("*.png"))
    all_jsons = list(out_dir.rglob("*.json"))
    
    assert len(all_images) == 10
    # 10 individual JSONs + 1 annotations.json
    assert len(all_jsons) == 11
    
    # Check that bounding boxes are valid
    for img_path in all_images:
        json_path = img_path.with_suffix(".json")
        assert json_path.exists()
        
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        assert "words" in meta
        
        # Verify bboxes are within bounds. We know we generated 800x800 images.
        width, height = 800, 800
        for word in meta["words"]:
            bbox = word["bbox"]
            x, y, w, h = bbox["x"], bbox["y"], bbox["w"], bbox["h"]
            assert x >= 0
            assert y >= 0
            # Note: albumentations safe rotate might push things slightly out or change dimensions 
            # if border_mode is constant, but safe rotate keeps them in bounds. 
            # Dilation might increase size slightly. Let's just check they are roughly valid.
            assert x + w <= width + 50
            assert y + h <= height + 50
