"""Shared base for torchvision classification models."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import torch
import torch.nn as nn

Device = str | torch.device


class ClassifierModel(nn.Module):
    """nn.Module with checkpoint and layer-freeze helpers for classifiers."""

    def __init__(self, device: Device = "cpu"):
        """Initialize the classifier.

        Args:
            device: Torch device string or device object.
        """
        super().__init__()
        self.device = torch.device(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a forward pass. Subclasses must implement this."""
        raise NotImplementedError

    @property
    def head(self) -> nn.Module:
        """Classifier head. Subclasses must override."""
        raise NotImplementedError

    def set_trainable(self, module: nn.Module, trainable: bool) -> None:
        """Enable or disable gradients for all parameters in ``module``.

        Args:
            module: Module whose parameters are updated.
            trainable: Whether parameters should require gradients.
        """
        for param in module.parameters():
            param.requires_grad = trainable

    def freeze(self) -> None:
        """Freeze all parameters."""
        self.set_trainable(self, False)

    def unfreeze(self) -> None:
        """Unfreeze all parameters."""
        self.set_trainable(self, True)

    def freeze_backbone(self) -> None:
        """Freeze feature extractor; keep head trainable."""
        self.freeze()
        self.set_trainable(self.head, True)

    def freeze_except_last_n(self, n: int) -> None:
        """Freeze all backbone children except the last ``n``.

        For ResNet, children look like: conv1, bn1, relu, maxpool,
        layer1..4, avgpool, fc. So n=1 is roughly head-only; n=2 is
        typically the last block group plus head.

        Args:
            n: Number of trailing backbone children to leave trainable.
        """
        if n < 0:
            raise ValueError("n must be >= 0")

        children = list(self.backbone.named_children())
        if n > len(children):
            raise ValueError(
                f"n={n} exceeds number of backbone children ({len(children)}): "
                f"{[name for name, _ in children]}"
            )

        self.freeze()
        if n == 0:
            return

        for _, module in children[-n:]:
            self.set_trainable(module, True)

    def unfreeze_modules(self, names: list[str]) -> None:
        """Unfreeze backbone children by name (e.g. ``['layer4', 'fc']``).

        Args:
            names: Backbone child module names to unfreeze.
        """
        child_map = dict(self.backbone.named_children())
        missing = [name for name in names if name not in child_map]
        if missing:
            raise ValueError(
                f"Unknown backbone modules {missing}. Available: {list(child_map)}"
            )
        for name in names:
            self.set_trainable(child_map[name], True)

    def trainable_parameters(self) -> Iterator[nn.Parameter]:
        """Yield parameters with ``requires_grad=True``."""
        return (p for p in self.parameters() if p.requires_grad)

    def apply_freeze_policy(
        self,
        freeze_backbone: bool = False,
        freeze_except_last_n: int | None = None,
    ) -> None:
        """Apply a freeze policy after the backbone is built.

        Args:
            freeze_backbone: If True, freeze everything except the head.
            freeze_except_last_n: If set, unfreeze only the last n children.
        """
        if freeze_backbone and freeze_except_last_n is not None:
            raise ValueError("Pass only one of freeze_backbone or freeze_except_last_n")
        if freeze_backbone:
            self.freeze_backbone()
        elif freeze_except_last_n is not None:
            self.freeze_except_last_n(freeze_except_last_n)

    def load(self, weights_path: str) -> ClassifierModel:
        """Load a state_dict or ``{'model_state_dict': ...}`` checkpoint.

        Args:
            weights_path: Path to a ``.pt`` / ``.pth`` checkpoint.

        Returns:
            Self, for fluent chaining.
        """
        path = Path(weights_path)
        if not path.exists():
            raise FileNotFoundError(f"Weights not found: {path}")

        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint

        self.load_state_dict(state_dict)
        self.to(self.device)
        return self

    def save(self, weights_path: str, **metadata) -> None:
        """Save model state_dict plus optional metadata.

        Args:
            weights_path: Destination checkpoint path.
            **metadata: Extra fields stored alongside the state dict.
        """
        path = Path(weights_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_state_dict": self.state_dict(),
            "model_name": self.__class__.__name__,
            **metadata,
        }
        torch.save(payload, path)
