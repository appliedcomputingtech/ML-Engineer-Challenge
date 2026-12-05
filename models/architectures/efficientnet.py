"""EfficientNet classification model (torchvision)."""

from __future__ import annotations

import torch.nn as nn
from torchvision import models

from models.architectures.base import ClassifierModel, Device

_EFFICIENTNET_BUILDERS = {
    "efficientnet_b0": models.efficientnet_b0,
    "efficientnet_b1": models.efficientnet_b1,
    "efficientnet_b2": models.efficientnet_b2,
    "efficientnet_b3": models.efficientnet_b3,
    "efficientnet_b4": models.efficientnet_b4,
}


class EfficientNetModel(ClassifierModel):
    """EfficientNet classifier.

    Example:
        model = EfficientNetModel(variant="efficientnet_b0", num_classes=100)
        model.freeze_backbone()
        logits = model(images)
    """

    def __init__(
        self,
        variant: str = "efficientnet_b0",
        num_classes: int = 1000,
        pretrained: bool = True,
        weights_path: str | None = None,
        device: Device = "cpu",
        freeze_backbone: bool = False,
        freeze_except_last_n: int | None = None,
    ):
        """Build an EfficientNet with a custom classification head.

        Args:
            variant: One of efficientnet_b0..b4.
            num_classes: Number of output classes.
            pretrained: Use ImageNet weights when ``weights_path`` is unset.
            weights_path: Optional checkpoint to load after construction.
            device: Torch device for the model.
            freeze_backbone: If True, train head only.
            freeze_except_last_n: If set, train only the last n children.
        """
        super().__init__(device=device)

        if variant not in _EFFICIENTNET_BUILDERS:
            raise ValueError(
                f"Unknown EfficientNet variant '{variant}'. "
                f"Choose from {list(_EFFICIENTNET_BUILDERS)}"
            )

        self.variant = variant
        self.num_classes = num_classes

        weights = "DEFAULT" if pretrained and weights_path is None else None
        backbone = _EFFICIENTNET_BUILDERS[variant](weights=weights)
        in_features = backbone.classifier[1].in_features
        backbone.classifier[1] = nn.Linear(in_features, num_classes)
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
        """Classification head (``backbone.classifier``)."""
        return self.backbone.classifier

    def forward(self, x):
        """Return class logits for input batch ``x``."""
        return self.backbone(x)
