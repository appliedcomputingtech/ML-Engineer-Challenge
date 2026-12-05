"""Tests for models.architectures.resnet.ResNetModel."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torchvision import models as tv_models

from models.architectures.resnet import ResNetModel


@pytest.fixture
def resnet18() -> ResNetModel:
    return ResNetModel(
        variant="resnet18",
        num_classes=10,
        pretrained=False,
        device="cpu",
    )


class TestResNetConstruction:
    def test_builds_and_forward_shape(self, resnet18):
        assert resnet18.variant == "resnet18"
        assert resnet18.num_classes == 10
        assert resnet18.head is resnet18.backbone.fc
        logits = resnet18(torch.randn(2, 3, 224, 224))
        assert logits.shape == (2, 10)

    def test_unknown_variant_raises(self):
        with pytest.raises(ValueError, match="Unknown ResNet variant"):
            ResNetModel(variant="resnet999", pretrained=False)

    def test_freeze_backbone_at_init(self):
        model = ResNetModel(
            variant="resnet18",
            num_classes=10,
            pretrained=False,
            freeze_backbone=True,
        )
        assert all(p.requires_grad for p in model.head.parameters())
        non_head = [
            p for name, p in model.backbone.named_parameters() if not name.startswith("fc.")
        ]
        assert all(not p.requires_grad for p in non_head)


class TestResNetWeights:
    def test_save_and_load_via_weights_path(self, resnet18, temp_weights_dir: Path):
        path = temp_weights_dir / "resnet18.pt"
        x = torch.randn(1, 3, 224, 224)
        resnet18.eval()
        with torch.no_grad():
            before = resnet18(x).clone()

        resnet18.save(str(path))
        loaded = ResNetModel(
            variant="resnet18",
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
            ResNetModel(
                variant="resnet18",
                num_classes=10,
                pretrained=False,
                weights_path=str(missing),
            )

    def test_mismatched_num_classes_checkpoint_raises(
        self, resnet18, temp_weights_dir: Path
    ):
        path = temp_weights_dir / "resnet18_10cls.pt"
        resnet18.save(str(path))
        with pytest.raises(RuntimeError):
            ResNetModel(
                variant="resnet18",
                num_classes=3,
                pretrained=False,
                weights_path=str(path),
            )

    def test_weights_path_skips_pretrained_download(self, temp_weights_dir: Path):
        path = temp_weights_dir / "seed.pt"
        ResNetModel(variant="resnet18", num_classes=10, pretrained=False).save(str(path))

        calls: list[object] = []

        def tracking_builder(weights=None):
            calls.append(weights)
            return tv_models.resnet18(weights=None)

        with patch.dict(
            "models.architectures.resnet._RESNET_BUILDERS",
            {"resnet18": tracking_builder},
        ):
            ResNetModel(
                variant="resnet18",
                num_classes=10,
                pretrained=True,
                weights_path=str(path),
            )

        assert calls == [None]

    def test_pretrained_without_weights_path_requests_default(self):
        calls: list[object] = []

        def tracking_builder(weights=None):
            calls.append(weights)
            return tv_models.resnet18(weights=None)

        with patch.dict(
            "models.architectures.resnet._RESNET_BUILDERS",
            {"resnet18": tracking_builder},
        ):
            ResNetModel(variant="resnet18", num_classes=10, pretrained=True)

        assert calls == ["DEFAULT"]
