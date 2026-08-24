"""Convert stage-1 page labels into line-level training data.

Reads synthetic page JSON labels (data_contracts/synthetic_page_label.schema.json),
crops each annotated text line from its page image, and writes:

  <output>/images/train/*.png   line crops for training
  <output>/images/val/*.png     line crops for validation (whole pages held out)
  <output>/train_labels.tsv     "<relative image path>\\t<line text>"
  <output>/val_labels.tsv       same format
  <output>/charset.json         character set for CTC training
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-dir", required=True, help="Folder with stage1 *_label JSON files.")
    parser.add_argument("--images-dir", required=True, help="Folder with page PNG images.")
    parser.add_argument("--output-dir", required=True, help="Destination for line crops + labels.")
    parser.add_argument("--val-fraction", type=float, default=0.02, help="Fraction of pages held out for validation.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--padding-px", type=int, default=4, help="Extra margin around each line bbox.")
    parser.add_argument("--min-text-length", type=int, default=2, help="Skip lines shorter than this.")
    return parser.parse_args()


def crop_line(image: Image.Image, bbox: list[float], padding: int) -> Image.Image:
    left, top, right, bottom = bbox
    left = max(0, int(left) - padding)
    top = max(0, int(top) - padding)
    right = min(image.width, int(right) + padding)
    bottom = min(image.height, int(bottom) + padding)
    if right <= left or bottom <= top:
        raise ValueError(f"Degenerate crop box: {bbox}")
    return image.crop((left, top, right, bottom))


def main() -> None:
    args = parse_args()
    labels_dir = Path(args.labels_dir)
    images_dir = Path(args.images_dir)
    output_dir = Path(args.output_dir)
    train_images = output_dir / "images" / "train"
    val_images = output_dir / "images" / "val"
    for folder in (train_images, val_images):
        folder.mkdir(parents=True, exist_ok=True)

    label_paths = sorted(labels_dir.glob("*.json"))
    if not label_paths:
        raise SystemExit(f"No label JSON files found in {labels_dir}")

    rng = random.Random(args.seed)
    texts: list[str] = []
    counts = {"train": 0, "val": 0}
    skipped_pages = 0

    for label_path in label_paths:
        label = json.loads(label_path.read_text(encoding="utf-8-sig"))
        split = "val" if rng.random() < args.val_fraction else "train"
        image_name = label.get("image", {}).get("file_name")
        lines = label.get("lines", [])
        if not image_name or not lines:
            skipped_pages += 1
            continue
        try:
            page_image = Image.open(images_dir / image_name)
            page_image.load()
        except FileNotFoundError:
            skipped_pages += 1
            continue

        stem = Path(image_name).stem
        destination = train_images if split == "train" else val_images
        labels_file = output_dir / f"{split}_labels.tsv"
        with labels_file.open("a", encoding="utf-8") as sink:
            for line in lines:
                text = (line.get("text") or "").strip()
                if len(text) < args.min_text_length:
                    continue
                try:
                    crop = crop_line(page_image, line["bbox_xyxy"], args.padding_px)
                except (KeyError, ValueError):
                    continue
                relative = f"images/{split}/{stem}_{line['id']}.png"
                crop.save(destination / f"{stem}_{line['id']}.png")
                sink.write(f"{relative}\t{text}\n")
                counts[split] += 1
                texts.append(text)

        page_image.close()

    from eotc_ocr.recognition.charset import save_charset

    save_charset(output_dir / "charset.json", sorted({char for text in texts for char in text}))

    total = counts["train"] + counts["val"]
    print(f"Pages skipped (missing image/lines): {skipped_pages}")
    print(f"Line samples: {total} (train={counts['train']}, val={counts['val']})")
    print(f"Charset size: {len(set(char for text in texts for char in text))}")
    print(f"Output written to {output_dir}")


if __name__ == "__main__":
    main()
