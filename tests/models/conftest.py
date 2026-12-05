"""Shared fixtures for model tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from models.architectures.base import ClassifierModel, Device


class TinyBackbone(nn.Module):
    """Small backbone with named children for freeze tests."""

    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(8, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.flatten(x)
        return self.fc(x)


class TinyClassifier(ClassifierModel):
    """Minimal ClassifierModel subclass for base-class tests."""

    def __init__(self, device: Device = "cpu", num_classes: int = 5):
        super().__init__(device=device)
        self.num_classes = num_classes
        self.backbone = TinyBackbone(num_classes=num_classes)
        self.to(self.device)

    @property
    def head(self) -> nn.Module:
        return self.backbone.fc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


@pytest.fixture
def tiny_classifier() -> TinyClassifier:
    return TinyClassifier(device="cpu", num_classes=5)


@pytest.fixture
def sample_batch() -> torch.Tensor:
    return torch.randn(2, 3, 32, 32)


@pytest.fixture
def temp_weights_dir(tmp_path: Path) -> Path:
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    return weights_dir
