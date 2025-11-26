"""Model definitions for emotion recognition."""

from __future__ import annotations

import torch
from torch import nn


class AudioCNN(nn.Module):
    def __init__(self, n_mfcc: int, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((n_mfcc // 4, 8)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear((n_mfcc // 4) * 8 * 32, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs.unsqueeze(1)  # add channel dim
        x = self.features(x)
        return self.classifier(x)


def build_audio_model(num_classes: int, n_mfcc: int = 40) -> nn.Module:
    return AudioCNN(n_mfcc=n_mfcc, num_classes=num_classes)


__all__ = ["AudioCNN", "build_audio_model"]
