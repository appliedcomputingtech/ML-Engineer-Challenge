"""Tests for models.architectures.yolo.YoloModel (Ultralytics mocked)."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from models.architectures.yolo import _YOLO_VARIANTS, YoloModel


@pytest.fixture
def mock_yolo_cls():
    with patch("ultralytics.YOLO") as mock_cls:
        instance = MagicMock()
        instance.model = MagicMock(name="nn_module")
        mock_cls.return_value = instance
        yield mock_cls, instance


class TestYoloConstruction:
    @pytest.mark.parametrize("variant,weights", list(_YOLO_VARIANTS.items()))
    def test_known_variants_map_to_weights(self, mock_yolo_cls, variant, weights):
        mock_cls, _ = mock_yolo_cls
        YoloModel(variant=variant)
        mock_cls.assert_called_once_with(weights)

    def test_device_moves_model(self, mock_yolo_cls):
        _, instance = mock_yolo_cls
        model = YoloModel(variant="yolov8n", device="cpu")
        instance.to.assert_called_once_with("cpu")
        assert model.device == "cpu"

    def test_device_none_skips_to(self, mock_yolo_cls):
        _, instance = mock_yolo_cls
        YoloModel(variant="yolov8s", device=None)
        instance.to.assert_not_called()

    def test_pt_path_variant(self, mock_yolo_cls):
        mock_cls, _ = mock_yolo_cls
        YoloModel(variant="some_custom.pt")
        mock_cls.assert_called_once_with("some_custom.pt")

    def test_weights_path_overrides_variant(self, mock_yolo_cls, tmp_path: Path):
        mock_cls, _ = mock_yolo_cls
        weights = tmp_path / "finetuned.pt"
        weights.write_bytes(b"fake")

        model = YoloModel(variant="yolov8n", weights_path=str(weights))
        mock_cls.assert_called_once_with(str(weights))
        assert model.weights_path == str(weights)

    def test_missing_weights_path_raises(self, mock_yolo_cls, tmp_path: Path):
        missing = tmp_path / "missing.pt"
        with pytest.raises(FileNotFoundError, match="Weights not found"):
            YoloModel(weights_path=str(missing))

    def test_unknown_variant_raises(self, mock_yolo_cls):
        with pytest.raises(ValueError, match="Unknown YOLO variant"):
            YoloModel(variant="yolo-not-real")

    def test_import_error_when_ultralytics_missing(self):
        with patch.dict(sys.modules, {"ultralytics": None}):
            with pytest.raises(ImportError, match="ultralytics is required"):
                YoloModel(variant="yolov8n")


class TestYoloApiDelegation:
    def test_nn_module_property(self, mock_yolo_cls):
        _, instance = mock_yolo_cls
        model = YoloModel(variant="yolov8n")
        assert model.nn_module is instance.model

    def test_train_and_predict_delegate_kwargs(self, mock_yolo_cls):
        _, instance = mock_yolo_cls
        model = YoloModel(variant="yolov8n")
        model.train(data_yaml="data.yaml", epochs=3, imgsz=320, batch=8)
        model.predict("img.jpg", conf=0.5)
        instance.train.assert_called_once_with(
            data="data.yaml", epochs=3, imgsz=320, batch=8
        )
        instance.predict.assert_called_once_with(source="img.jpg", conf=0.5)

    def test_val_and_export_delegate(self, mock_yolo_cls):
        _, instance = mock_yolo_cls
        model = YoloModel(variant="yolov8n")
        model.val(split="test")
        model.export(format="onnx")
        instance.val.assert_called_once_with(split="test")
        instance.export.assert_called_once_with(format="onnx")


class TestYoloSaveLoad:
    def test_load_reloads_checkpoint(self, mock_yolo_cls, tmp_path: Path):
        mock_cls, instance = mock_yolo_cls
        weights = tmp_path / "best.pt"
        weights.write_bytes(b"fake")

        model = YoloModel(variant="yolov8n", device="cpu")
        mock_cls.reset_mock()
        instance.to.reset_mock()

        result = model.load(str(weights))
        mock_cls.assert_called_once_with(str(weights))
        instance.to.assert_called_once_with("cpu")
        assert result is model
        assert model.weights_path == str(weights)

    def test_load_with_device_none_skips_to(self, mock_yolo_cls, tmp_path: Path):
        mock_cls, instance = mock_yolo_cls
        weights = tmp_path / "best.pt"
        weights.write_bytes(b"fake")

        model = YoloModel(variant="yolov8n", device=None)
        mock_cls.reset_mock()
        instance.to.reset_mock()

        model.load(str(weights))
        mock_cls.assert_called_once_with(str(weights))
        instance.to.assert_not_called()

    def test_load_missing_raises(self, mock_yolo_cls, tmp_path: Path):
        model = YoloModel(variant="yolov8n")
        with pytest.raises(FileNotFoundError, match="Weights not found"):
            model.load(str(tmp_path / "nope.pt"))

    def test_save_creates_dirs_and_delegates(self, mock_yolo_cls, tmp_path: Path):
        _, instance = mock_yolo_cls
        model = YoloModel(variant="yolov8n")
        dest = tmp_path / "out" / "weights.pt"
        model.save(str(dest))
        assert dest.parent.exists()
        instance.save.assert_called_once_with(str(dest))
