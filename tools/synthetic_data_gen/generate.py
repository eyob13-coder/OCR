import argparse
import json
import logging
import random
import uuid
from pathlib import Path
from typing import Any

import albumentations as A
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def parse_args():
    parser = argparse.ArgumentParser(description="Synthetic Data Generator for EOTC OCR")
    parser.add_argument("--count", type=int, default=10, help="Number of images to generate")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--split", type=str, default="0.8,0.1,0.1", help="Train/val/test split ratio")
    parser.add_argument("--script", type=str, choices=["geez", "amharic", "mixed"], default="geez", help="Script language")
    parser.add_argument("--style", type=str, choices=["printed", "handwritten", "degraded", "all"], default="degraded", help="Image style/augmentations")
    return parser.parse_args()


def load_words(script: str) -> list[str]:
    base_dir = Path(__file__).resolve().parent.parent.parent
    geez_path = base_dir / "data" / "wordlists" / "geez_words.txt"
    amh_path = base_dir / "data" / "wordlists" / "amharic_words.txt"
    
    words = []
    if script in ("geez", "mixed") and geez_path.exists():
        words.extend(geez_path.read_text(encoding="utf-8").splitlines())
    if script in ("amharic", "mixed") and amh_path.exists():
        words.extend(amh_path.read_text(encoding="utf-8").splitlines())
        
    if not words:
        # Fallback if lists don't exist
        words = ["በስመ", "አብ", "ወወልድ", "ወመንፈስ", "ቅዱስ", "አሐዱ", "አምላክ"]
    return [w.strip() for w in words if w.strip()]


def load_fonts() -> list[Path]:
    base_dir = Path(__file__).resolve().parent.parent.parent
    font_dir = base_dir / "assets" / "fonts"
    fonts = list(font_dir.glob("*.ttf"))
    
    # Fallback to synthetic/fonts if available
    if not fonts:
        fonts = list((base_dir / "synthetic" / "fonts").glob("*.ttf"))
    return fonts


def generate_text_image(words: list[str], font_path: Path, width=800, height=800):
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    
    try:
        font_size = random.randint(24, 48)
        font = ImageFont.truetype(str(font_path), size=font_size)
    except Exception:
        font = ImageFont.load_default()
        font_size = 16

    num_words = random.randint(10, 50)
    selected_words = random.choices(words, k=num_words)
    
    x, y = 50, 50
    line_height = int(font_size * 1.5)
    
    bboxes = []
    ground_truth = []
    current_line = []
    
    for word in selected_words:
        # getbbox returns (left, top, right, bottom)
        bbox = font.getbbox(word)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        
        if x + w > width - 50:
            x = 50
            y += line_height
            ground_truth.append(" ".join(current_line))
            current_line = []
            
        if y + line_height > height - 50:
            break
            
        draw.text((x, y), word, font=font, fill="black")
        
        # Bbox in COCO format: [x, y, width, height]
        # Adding some padding for visual accuracy
        y_offset = bbox[1]
        bboxes.append([x, y + y_offset, w, h])
        current_line.append(word)
        
        x += w + font.getlength(" ")
        
    if current_line:
        ground_truth.append(" ".join(current_line))
        
    return img, bboxes, [w for line in ground_truth for w in line.split()], "\n".join(ground_truth)


def get_augmentations(style: str):
    transforms = []
    if style in ("degraded", "all"):
        transforms.extend([
            A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1, p=0.8),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.5),
            A.SafeRotate(limit=5, border_mode=cv2.BORDER_CONSTANT, value=(255, 255, 255), p=0.7),
        ])
    return A.Compose(
        transforms,
        bbox_params=A.BboxParams(format='coco', label_fields=['labels'])
    )


def apply_ink_bleed(img_arr: np.ndarray) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    # Erode the image (dilate the black text)
    return cv2.erode(img_arr, kernel, iterations=1)


def apply_scan_lines(img_arr: np.ndarray) -> np.ndarray:
    h, w, c = img_arr.shape
    for y in range(0, h, random.randint(4, 10)):
        if random.random() < 0.3:
            val = random.randint(-30, 30)
            img_arr[y, :, :] = np.clip(img_arr[y, :, :].astype(np.int16) + val, 0, 255).astype(np.uint8)
    return img_arr


def main():
    args = parse_args()
    
    out_dir = Path(args.output_dir)
    splits = [float(x) for x in args.split.split(",")]
    assert sum(splits) == 1.0, "Splits must sum to 1.0"
    
    words = load_words(args.script)
    fonts = load_fonts()
    if not fonts:
        logging.error("No fonts found in assets/fonts/ or synthetic/fonts/")
        return
        
    transform = get_augmentations(args.style)
    
    coco_data = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "word"}]
    }
    
    annotation_id = 1
    
    for split_name in ["train", "val", "test"]:
        (out_dir / split_name).mkdir(parents=True, exist_ok=True)
        
    train_count = int(args.count * splits[0])
    val_count = int(args.count * splits[1])
    
    for i in range(args.count):
        if i < train_count:
            split_dir = "train"
        elif i < train_count + val_count:
            split_dir = "val"
        else:
            split_dir = "test"
            
        font_path = random.choice(fonts)
        img, bboxes, word_texts, ground_truth = generate_text_image(words, font_path)
        
        # Ensure we have valid bboxes
        valid_bboxes, valid_labels = [], []
        for bbox, text in zip(bboxes, word_texts):
            # albumentations coco requires w,h > 0
            if bbox[2] > 0 and bbox[3] > 0:
                valid_bboxes.append(bbox)
                valid_labels.append(text)
        
        img_arr = np.array(img)
        
        # Apply albumentations
        try:
            transformed = transform(image=img_arr, bboxes=valid_bboxes, labels=valid_labels)
            img_arr = transformed["image"]
            aug_bboxes = transformed["bboxes"]
            aug_labels = transformed["labels"]
        except ValueError as e:
            logging.warning(f"Augmentation failed for image {i}: {e}. Skipping aug.")
            aug_bboxes = valid_bboxes
            aug_labels = valid_labels
            
        if args.style in ("degraded", "all"):
            if random.random() < 0.5:
                img_arr = apply_ink_bleed(img_arr)
            if random.random() < 0.3:
                img_arr = apply_scan_lines(img_arr)
                
        final_img = Image.fromarray(img_arr)
        
        image_id = str(uuid.uuid4())
        image_filename = f"{image_id}.png"
        image_path = out_dir / split_dir / image_filename
        
        final_img.save(image_path)
        
        # Individual JSON
        words_meta = []
        for bbox, text in zip(aug_bboxes, aug_labels):
            words_meta.append({
                "text": text,
                "bbox": {"x": int(bbox[0]), "y": int(bbox[1]), "w": int(bbox[2]), "h": int(bbox[3])}
            })
            
            coco_data["annotations"].append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": 1,
                "bbox": [bbox[0], bbox[1], bbox[2], bbox[3]],
                "attributes": {"text": text}
            })
            annotation_id += 1
            
        meta = {
            "image_id": image_id,
            "text_ground_truth": ground_truth,
            "language": args.script,
            "style": args.style,
            "words": words_meta
        }
        
        (out_dir / split_dir / f"{image_id}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        
        coco_data["images"].append({
            "id": image_id,
            "file_name": f"{split_dir}/{image_filename}",
            "width": final_img.width,
            "height": final_img.height
        })
        
        logging.info(f"Generated {split_dir}/{image_filename}")
        
    (out_dir / "annotations.json").write_text(json.dumps(coco_data, ensure_ascii=False, indent=2), encoding="utf-8")
    logging.info(f"Generated {args.count} images and saved to {out_dir}")

if __name__ == "__main__":
    main()
