"""ResNet classification model (torchvision)."""

from __future__ import annotations

import torch.nn as nn
from torchvision import models

from models.architectures.base import ClassifierModel, Device

_RESNET_BUILDERS = {
    "resnet18": models.resnet18,
    "resnet34": models.resnet34,
    "resnet50": models.resnet50,
    "resnet101": models.resnet101,
    "resnet152": models.resnet152,
}


class ResNetModel(ClassifierModel):
    """ResNet classifier.

    Example:
        model = ResNetModel(variant="resnet50", num_classes=200, pretrained=True)
        model.freeze_except_last_n(2)
        logits = model(images)
    """

    def __init__(
        self,
        variant: str = "resnet50",
        num_classes: int = 1000,
        pretrained: bool = True,
        weights_path: str | None = None,
        device: Device = "cpu",
        freeze_backbone: bool = False,
        freeze_except_last_n: int | None = None,
    ):
        """Build a ResNet with a custom classification head.

        Args:
            variant: One of resnet18/34/50/101/152.
            num_classes: Number of output classes.
            pretrained: Use ImageNet weights when ``weights_path`` is unset.
            weights_path: Optional checkpoint to load after construction.
            device: Torch device for the model.
            freeze_backbone: If True, train head only.
            freeze_except_last_n: If set, train only the last n children.
        """
        super().__init__(device=device)

        if variant not in _RESNET_BUILDERS:
            raise ValueError(
                f"Unknown ResNet variant '{variant}'. "
                f"Choose from {list(_RESNET_BUILDERS)}"
            )

        self.variant = variant
        self.num_classes = num_classes

        weights = "DEFAULT" if pretrained and weights_path is None else None
        backbone = _RESNET_BUILDERS[variant](weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Linear(in_features, num_classes)
        self.backbone = backbone

        if weights_path is not None:
            self.load(weights_path)
        else:
            self.to(self.device)

        self.apply_freeze_policy(
            freeze_backbone=freeze_backbone,
            freeze_except_last_n=freeze_except_last_n,
        )

    @property
    def head(self) -> nn.Module:
        """Final fully connected classification layer."""
        return self.backbone.fc

    def forward(self, x):
        """Return class logits for input batch ``x``."""
        return self.backbone(x)
