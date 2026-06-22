"""Training script for the manuscript region classifier.

Trains a MobileNetV3-Small model to distinguish text regions from
Saint Yared hymn notation regions. Only the final classifier head
is fine-tuned; all backbone layers are frozen.

Usage:
    python tools/train_region_classifier.py \\
        --data_dir data/regions \\
        --output models/region_classifier.pt \\
        --epochs 20 \\
        --batch_size 16 \\
        --lr 0.001

Expected directory structure:
    data/regions/
    ├── text/          # Images of text regions
    └── notation/      # Images of Yared notation regions
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the manuscript region classifier (MobileNetV3-Small)."
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/regions",
        help="Root directory containing text/ and notation/ subdirectories.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="models/region_classifier.pt",
        help="Path to save the best checkpoint.",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs.")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument(
        "--val_split",
        type=float,
        default=0.2,
        help="Fraction of data used for validation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import DataLoader, random_split
        from torchvision import models, transforms
        from torchvision.datasets import ImageFolder
    except ImportError:
        logger.error(
            "PyTorch and torchvision are required. "
            "Install with: pip install 'eotc-ocr[ml]'"
        )
        return

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        logger.error("Data directory does not exist: %s", data_dir)
        return

    # Check for training images
    text_dir = data_dir / "text"
    notation_dir = data_dir / "notation"
    if not text_dir.exists() or not notation_dir.exists():
        logger.error(
            "Expected subdirectories 'text/' and 'notation/' inside %s", data_dir
        )
        return

    text_count = len(list(text_dir.glob("*.*"))) - len(list(text_dir.glob(".gitkeep")))
    notation_count = len(list(notation_dir.glob("*.*"))) - len(
        list(notation_dir.glob(".gitkeep"))
    )
    if text_count == 0 or notation_count == 0:
        logger.error(
            "No training images found. Place images in %s/text/ and %s/notation/",
            data_dir,
            data_dir,
        )
        return

    logger.info(
        "Found %d text images and %d notation images.", text_count, notation_count
    )

    # Data augmentation and preprocessing
    train_transforms = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.3, contrast=0.2, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )

    val_transforms = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )

    # Load full dataset with training transforms first (we'll override for val)
    full_dataset = ImageFolder(root=str(data_dir), transform=train_transforms)
    logger.info("Classes found: %s", full_dataset.class_to_idx)

    # Split into train and validation
    total = len(full_dataset)
    val_size = int(total * args.val_split)
    train_size = total - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    # Override transforms for validation subset
    val_dataset.dataset = ImageFolder(root=str(data_dir), transform=val_transforms)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    # Build model: MobileNetV3-Small with frozen backbone
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)

    # Freeze all backbone layers — only fine-tune the classifier head
    for param in model.features.parameters():
        param.requires_grad = False

    # Replace final layer for our number of classes
    num_classes = len(full_dataset.classes)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)

    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr
    )

    # Training loop
    best_val_acc = 0.0
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        # Train
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            train_correct += (predicted == labels).sum().item()
            train_total += labels.size(0)

        train_acc = train_correct / train_total if train_total > 0 else 0.0

        # Validate
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                val_correct += (predicted == labels).sum().item()
                val_total += labels.size(0)

        val_acc = val_correct / val_total if val_total > 0 else 0.0

        logger.info(
            "Epoch %d/%d — Train Loss: %.4f, Train Acc: %.4f, Val Acc: %.4f",
            epoch + 1,
            args.epochs,
            train_loss / train_total if train_total > 0 else 0.0,
            train_acc,
            val_acc,
        )

        # Save best checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), output_path)
            logger.info("Saved best checkpoint (val_acc=%.4f) to %s", val_acc, output_path)

    logger.info("Training complete. Best validation accuracy: %.4f", best_val_acc)


if __name__ == "__main__":
    main()
