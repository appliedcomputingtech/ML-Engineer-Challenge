"""Tests for models.architectures.efficientnet.EfficientNetModel."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torchvision import models as tv_models

from models.architectures.efficientnet import EfficientNetModel


@pytest.fixture
def efficientnet_b0() -> EfficientNetModel:
    return EfficientNetModel(
        variant="efficientnet_b0",
        num_classes=10,
        pretrained=False,
        device="cpu",
    )


class TestEfficientNetConstruction:
    def test_builds_and_forward_shape(self, efficientnet_b0):
        assert efficientnet_b0.variant == "efficientnet_b0"
        assert efficientnet_b0.num_classes == 10
        assert efficientnet_b0.head is efficientnet_b0.backbone.classifier
        logits = efficientnet_b0(torch.randn(2, 3, 224, 224))
        assert logits.shape == (2, 10)

    def test_unknown_variant_raises(self):
        with pytest.raises(ValueError, match="Unknown EfficientNet variant"):
            EfficientNetModel(variant="efficientnet_b99", pretrained=False)

    def test_freeze_backbone_at_init(self):
        model = EfficientNetModel(
            variant="efficientnet_b0",
            num_classes=10,
            pretrained=False,
            freeze_backbone=True,
        )
        assert all(p.requires_grad for p in model.head.parameters())
        non_head = [
            p
            for name, p in model.backbone.named_parameters()
            if not name.startswith("classifier.")
        ]
        assert all(not p.requires_grad for p in non_head)


class TestEfficientNetWeights:
    def test_save_and_load_via_weights_path(self, efficientnet_b0, temp_weights_dir: Path):
        path = temp_weights_dir / "efficientnet_b0.pt"
        x = torch.randn(1, 3, 224, 224)
        efficientnet_b0.eval()
        with torch.no_grad():
            before = efficientnet_b0(x).clone()

        efficientnet_b0.save(str(path))
        loaded = EfficientNetModel(
            variant="efficientnet_b0",
            num_classes=10,
            pretrained=False,
            weights_path=str(path),
        )
        loaded.eval()
        with torch.no_grad():
            after = loaded(x)
        assert torch.allclose(before, after)

    def test_load_missing_weights_raises(self, temp_weights_dir: Path):
        missing = temp_weights_dir / "gone.pt"
        with pytest.raises(FileNotFoundError):
            EfficientNetModel(
                variant="efficientnet_b0",
                num_classes=10,
                pretrained=False,
                weights_path=str(missing),
            )

    def test_mismatched_num_classes_checkpoint_raises(
        self, efficientnet_b0, temp_weights_dir: Path
    ):
        path = temp_weights_dir / "eff_10cls.pt"
        efficientnet_b0.save(str(path))
        with pytest.raises(RuntimeError):
            EfficientNetModel(
                variant="efficientnet_b0",
                num_classes=3,
                pretrained=False,
                weights_path=str(path),
            )

    def test_weights_path_skips_pretrained_download(self, temp_weights_dir: Path):
        path = temp_weights_dir / "seed.pt"
        EfficientNetModel(
            variant="efficientnet_b0", num_classes=10, pretrained=False
        ).save(str(path))

        calls: list[object] = []

        def tracking_builder(weights=None):
            calls.append(weights)
            return tv_models.efficientnet_b0(weights=None)

        with patch.dict(
            "models.architectures.efficientnet._EFFICIENTNET_BUILDERS",
            {"efficientnet_b0": tracking_builder},
        ):
            EfficientNetModel(
                variant="efficientnet_b0",
                num_classes=10,
                pretrained=True,
                weights_path=str(path),
            )

        assert calls == [None]

    def test_pretrained_without_weights_path_requests_default(self):
        calls: list[object] = []

        def tracking_builder(weights=None):
            calls.append(weights)
            return tv_models.efficientnet_b0(weights=None)

        with patch.dict(
            "models.architectures.efficientnet._EFFICIENTNET_BUILDERS",
            {"efficientnet_b0": tracking_builder},
        ):
            EfficientNetModel(
                variant="efficientnet_b0", num_classes=10, pretrained=True
            )

        assert calls == ["DEFAULT"]
