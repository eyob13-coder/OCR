"""CRNN text-line recognition model trained with CTC loss."""

from __future__ import annotations

import torch
import torch.nn as nn

IMG_HEIGHT = 64


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, pool_height: bool) -> None:
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(out_channels),
        ]
        if pool_height:
            # Pool only over height so the time axis (width) survives for CTC.
            layers.append(nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CRNN(nn.Module):
    """CNN feature extractor + BiLSTM sequence model + per-timestep classifier.

    Input:  (B, 1, H, W) grayscale line image, H == img_height, W % 8 == 0.
    Output: (T, B, num_classes+1) log-probabilities for CTCLoss.
    """

    def __init__(self, num_classes: int, img_height: int = IMG_HEIGHT) -> None:
        super().__init__()
        if img_height % 8 != 0:
            raise ValueError("img_height must be divisible by 8")
        self.img_height = img_height
        self.cnn = nn.Sequential(
            ConvBlock(1, 32, pool_height=True),   # H/2
            ConvBlock(32, 64, pool_height=True),  # H/4
            ConvBlock(64, 128, pool_height=True),  # H/8
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(256),
        )
        self.rnn = nn.LSTM(
            input_size=256 * (img_height // 8),
            hidden_size=256,
            num_layers=2,
            bidirectional=True,
            batch_first=False,
        )
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.cnn(x)                    # (B, 256, H/8, W)
        b, c, h, w = features.shape
        features = features.view(b, c * h, w)     # (B, C*H', W)
        features = features.permute(2, 0, 1)      # (W, B, C*H') - time first
        sequence, _ = self.rnn(features)          # (T, B, 1024)
        return self.classifier(sequence).log_softmax(2)
