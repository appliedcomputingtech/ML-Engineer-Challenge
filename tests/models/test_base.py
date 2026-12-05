"""Tests for models.architectures.base.ClassifierModel."""

from __future__ import annotations

import pytest
import torch

from models.architectures.base import ClassifierModel
from tests.models.conftest import TinyClassifier


class TestClassifierModelBasics:
    def test_abstract_forward_and_head_require_subclass(self):
        model = ClassifierModel(device="cpu")
        with pytest.raises(NotImplementedError):
            model.forward(torch.zeros(1, 3, 8, 8))
        with pytest.raises(NotImplementedError):
            _ = model.head

    def test_forward_output_shape(self, tiny_classifier, sample_batch):
        logits = tiny_classifier(sample_batch)
        assert logits.shape == (2, 5)

    def test_device_string(self, tiny_classifier):
        assert isinstance(tiny_classifier.device, torch.device)
        assert tiny_classifier.device.type == "cpu"

    def test_device_torch_device_object(self):
        model = TinyClassifier(device=torch.device("cpu"), num_classes=5)
        assert model.device == torch.device("cpu")


class TestFreezeHelpers:
    def test_freeze_disables_all_grads(self, tiny_classifier):
        tiny_classifier.freeze()
        assert all(not p.requires_grad for p in tiny_classifier.parameters())

    def test_unfreeze_enables_all_grads(self, tiny_classifier):
        tiny_classifier.freeze()
        tiny_classifier.unfreeze()
        assert all(p.requires_grad for p in tiny_classifier.parameters())

    def test_freeze_backbone_keeps_head_trainable(self, tiny_classifier):
        tiny_classifier.freeze_backbone()
        assert all(p.requires_grad for p in tiny_classifier.head.parameters())
        backbone_non_head = [
            p
            for name, p in tiny_classifier.backbone.named_parameters()
            if not name.startswith("fc.")
        ]
        assert backbone_non_head
        assert all(not p.requires_grad for p in backbone_non_head)

    def test_freeze_except_last_n(self, tiny_classifier):
        tiny_classifier.freeze_except_last_n(2)
        children = list(tiny_classifier.backbone.named_children())
        frozen_names = {name for name, _ in children[:-2]}
        trainable_names = {name for name, _ in children[-2:]}

        for name, module in tiny_classifier.backbone.named_children():
            params = list(module.parameters())
            if not params:
                continue
            if name in frozen_names:
                assert all(not p.requires_grad for p in params)
            if name in trainable_names:
                assert all(p.requires_grad for p in params)

    def test_freeze_except_last_n_zero_freezes_all(self, tiny_classifier):
        tiny_classifier.freeze_except_last_n(0)
        assert all(not p.requires_grad for p in tiny_classifier.parameters())

    def test_freeze_except_last_n_rejects_negative(self, tiny_classifier):
        with pytest.raises(ValueError, match="n must be >= 0"):
            tiny_classifier.freeze_except_last_n(-1)

    def test_freeze_except_last_n_rejects_too_large(self, tiny_classifier):
        n_children = len(list(tiny_classifier.backbone.named_children()))
        with pytest.raises(ValueError, match="exceeds number of backbone children"):
            tiny_classifier.freeze_except_last_n(n_children + 1)

    def test_unfreeze_modules(self, tiny_classifier):
        tiny_classifier.freeze()
        tiny_classifier.unfreeze_modules(["fc"])
        assert all(p.requires_grad for p in tiny_classifier.backbone.fc.parameters())
        assert all(not p.requires_grad for p in tiny_classifier.backbone.conv.parameters())

    def test_unfreeze_modules_unknown_name(self, tiny_classifier):
        with pytest.raises(ValueError, match="Unknown backbone modules"):
            tiny_classifier.unfreeze_modules(["not_a_layer"])

    def test_unfreeze_modules_empty_list_is_noop(self, tiny_classifier):
        tiny_classifier.freeze()
        tiny_classifier.unfreeze_modules([])
        assert all(not p.requires_grad for p in tiny_classifier.parameters())

    def test_trainable_parameters(self, tiny_classifier):
        tiny_classifier.freeze_backbone()
        trainable = list(tiny_classifier.trainable_parameters())
        assert trainable
        assert all(p.requires_grad for p in trainable)
        assert len(trainable) == len(list(tiny_classifier.head.parameters()))


class TestFreezePolicy:
    def test_apply_freeze_backbone(self, tiny_classifier):
        tiny_classifier.apply_freeze_policy(freeze_backbone=True)
        assert all(p.requires_grad for p in tiny_classifier.head.parameters())

    def test_apply_freeze_except_last_n(self, tiny_classifier):
        tiny_classifier.apply_freeze_policy(freeze_except_last_n=1)
        assert all(p.requires_grad for p in tiny_classifier.backbone.fc.parameters())
        assert all(not p.requires_grad for p in tiny_classifier.backbone.conv.parameters())

    def test_apply_rejects_both_options(self, tiny_classifier):
        with pytest.raises(ValueError, match="Pass only one"):
            tiny_classifier.apply_freeze_policy(
                freeze_backbone=True, freeze_except_last_n=1
            )

    def test_apply_neither_option_is_noop(self, tiny_classifier):
        tiny_classifier.apply_freeze_policy()
        assert all(p.requires_grad for p in tiny_classifier.parameters())


class TestSaveLoad:
    def test_save_and_load_roundtrip(self, tiny_classifier, temp_weights_dir, sample_batch):
        path = temp_weights_dir / "tiny.pt"
        tiny_classifier.eval()
        with torch.no_grad():
            before = tiny_classifier(sample_batch).clone()

        tiny_classifier.save(str(path), epoch=3, accuracy=0.9)
        assert path.exists()

        loaded = TinyClassifier(device="cpu", num_classes=5)
        loaded.load(str(path))
        loaded.eval()
        with torch.no_grad():
            after = loaded(sample_batch)

        assert torch.allclose(before, after)

    def test_save_includes_metadata(self, tiny_classifier, temp_weights_dir):
        path = temp_weights_dir / "meta.pt"
        tiny_classifier.save(str(path), epoch=7)
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        assert "model_state_dict" in checkpoint
        assert checkpoint["model_name"] == "TinyClassifier"
        assert checkpoint["epoch"] == 7

    def test_load_raw_state_dict(self, tiny_classifier, temp_weights_dir, sample_batch):
        path = temp_weights_dir / "raw.pt"
        torch.save(tiny_classifier.state_dict(), path)

        loaded = TinyClassifier(device="cpu", num_classes=5)
        loaded.load(str(path))
        loaded.eval()
        tiny_classifier.eval()
        with torch.no_grad():
            assert torch.allclose(tiny_classifier(sample_batch), loaded(sample_batch))

    def test_load_missing_file(self, tiny_classifier, temp_weights_dir):
        missing = temp_weights_dir / "missing.pt"
        with pytest.raises(FileNotFoundError, match="Weights not found"):
            tiny_classifier.load(str(missing))

    def test_save_creates_parent_dirs(self, tiny_classifier, temp_weights_dir):
        path = temp_weights_dir / "nested" / "dir" / "model.pt"
        tiny_classifier.save(str(path))
        assert path.exists()

    def test_load_mismatched_num_classes_raises(
        self, tiny_classifier, temp_weights_dir, sample_batch
    ):
        path = temp_weights_dir / "five_classes.pt"
        tiny_classifier.save(str(path))

        other = TinyClassifier(device="cpu", num_classes=7)
        with pytest.raises(RuntimeError):
            other.load(str(path))

    def test_load_corrupt_checkpoint_raises(self, tiny_classifier, temp_weights_dir):
        path = temp_weights_dir / "corrupt.pt"
        path.write_bytes(b"not a torch checkpoint")
        with pytest.raises(Exception):
            tiny_classifier.load(str(path))

    def test_load_non_state_dict_payload_raises(self, tiny_classifier, temp_weights_dir):
        path = temp_weights_dir / "bad_payload.pt"
        torch.save({"unexpected": [1, 2, 3]}, path)
        with pytest.raises(Exception):
            tiny_classifier.load(str(path))
