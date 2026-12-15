"""Tests for optimize config loading and TensorRT probe helpers."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from models.mlflow_tracking.resolve import resolve_optimize_checkpoint
from models.optimization.config import (
    ClassifyOptimizeConfig,
    DetectOptimizeConfig,
    load_optimize_config,
)
from models.optimization.tensorrt_utils import (
    probe_tensorrt,
    tensorrt_environment_metadata,
)

_FAKE_URI = "models:/test_model/1"


def _write_optimize_yaml(path: Path, payload: dict) -> Path:
    path.write_text(yaml.safe_dump(payload))
    return path


def _model(**kwargs) -> dict:
    model = {"mlflow_model_uri": _FAKE_URI, **kwargs}
    return model


def test_load_optimize_config_classifier_onnx_only(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="efficientnet",
            variant="efficientnet_b0",
            num_classes=10,
            weights_path=str(weights),
        ),
        "export": {
            "formats": ["onnx"],
            "image_size": 224,
            "batch_size": 1,
        },
        "calibration": {},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    loaded = load_optimize_config(path)
    assert isinstance(loaded, ClassifyOptimizeConfig)
    assert loaded.model.architecture == "efficientnet"
    assert loaded.export.formats == ["onnx"]
    assert loaded.calibration.dataset is None
    assert loaded.model.mlflow_model_uri == _FAKE_URI


def test_load_optimize_config_requires_calib_dataset_for_int8(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="resnet",
            variant="resnet18",
            num_classes=10,
            weights_path=str(weights),
        ),
        "export": {"formats": ["onnx_int8"]},
        "calibration": {},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(ValueError, match="calibration.dataset"):
        load_optimize_config(path)


def test_load_optimize_config_missing_weights_file(tmp_path: Path):
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="efficientnet",
            variant="efficientnet_b0",
            num_classes=10,
            weights_path=str(tmp_path / "missing.pt"),
        ),
        "export": {"formats": ["onnx"]},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(FileNotFoundError, match="weights_path"):
        load_optimize_config(path)


def test_load_optimize_config_model_uri_overrides_missing_weights(
    tmp_path: Path,
):
    """CLI ``--model-uri`` must win even when YAML weights_path is gone."""
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": {
            "architecture": "efficientnet",
            "variant": "efficientnet_b0",
            "num_classes": 10,
            "weights_path": str(tmp_path / "missing.pt"),
            "mlflow_model_name": "old_model",
            "mlflow_model_version": "9",
        },
        "export": {"formats": ["onnx"]},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    loaded = load_optimize_config(path, model_uri="models:/demo/1")
    assert loaded.model.weights_path is None
    assert loaded.model.mlflow_model_uri == "models:/demo/1"
    assert loaded.model.mlflow_model_name is None
    assert loaded.model.mlflow_model_version is None
    assert loaded.model.mlflow_model_alias is None


def test_load_optimize_config_requires_mlflow_identity(tmp_path: Path):
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": {
            "architecture": "efficientnet",
            "variant": "efficientnet_b0",
            "num_classes": 10,
        },
        "export": {"formats": ["onnx"]},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(ValueError, match="mlflow_model_uri|mlflow_model_name"):
        load_optimize_config(path)


def test_resolve_rejects_missing_mlflow_without_weights(tmp_path: Path):
    with pytest.raises(ValueError, match="mlflow_model_uri|mlflow_model_name"):
        resolve_optimize_checkpoint(
            weights_path=None,
            download_dir=tmp_path / "dl",
        )


def test_load_optimize_config_mlflow_name_allows_null_weights(tmp_path: Path):
    cfg = {
        "experiment": {"name": "yolo_opt", "output_dir": str(tmp_path / "out")},
        "model": {
            "architecture": "yolo",
            "variant": "yolov8n",
            "weights_path": None,
            "mlflow_model_name": "yolov8n_detection",
        },
        "export": {"formats": ["onnx"]},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    loaded = load_optimize_config(path)
    assert isinstance(loaded, DetectOptimizeConfig)
    assert loaded.model.weights_path is None
    assert loaded.model.mlflow_model_name == "yolov8n_detection"


def test_load_optimize_config_rejects_disabled_mlflow(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="efficientnet",
            variant="efficientnet_b0",
            num_classes=10,
            weights_path=str(weights),
        ),
        "export": {"formats": ["onnx"]},
        "mlflow": {"enabled": False},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(ValueError, match="mlflow.enabled cannot be false"):
        load_optimize_config(path)


def test_load_optimize_config_yolo_requires_data_yaml_for_int8(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = {
        "experiment": {"name": "yolo_opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="yolo",
            variant="yolov8n",
            weights_path=str(weights),
        ),
        "export": {"formats": ["onnx_int8"]},
        "calibration": {},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(ValueError, match="dataset_id"):
        load_optimize_config(path)


def test_probe_tensorrt_returns_status():
    status = probe_tensorrt()
    assert isinstance(status.available, bool)
    meta = tensorrt_environment_metadata(status)
    assert "available" in meta
    assert "cuda_available" in meta


def test_load_optimize_config_rejects_unknown_format(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="efficientnet",
            variant="efficientnet_b0",
            num_classes=10,
            weights_path=str(weights),
        ),
        "export": {"formats": ["onnx", "tensorrt"]},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(ValueError, match="Unsupported export formats"):
        load_optimize_config(path)


def test_load_optimize_config_requires_num_classes_for_classifier(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="resnet",
            variant="resnet18",
            weights_path=str(weights),
        ),
        "export": {"formats": ["onnx"]},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(ValueError, match="num_classes"):
        load_optimize_config(path)


def test_load_optimize_config_rejects_nonpositive_image_size(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="efficientnet",
            variant="efficientnet_b0",
            num_classes=10,
            weights_path=str(weights),
        ),
        "export": {"formats": ["onnx"], "image_size": 0},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(ValueError, match="image_size"):
        load_optimize_config(path)


def test_load_optimize_config_yolo_int8_with_data_yaml(
    tmp_path: Path, catalog_db: Path
):
    from tests.models.conftest import register_yolo_dataset

    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    yolo_root = tmp_path / "yolo_ds"
    yolo_root.mkdir()
    data_yaml = yolo_root / "data.yaml"
    data_yaml.write_text("path: .\ntrain: images\nval: images\nnames: {0: a}\n")
    dataset_id = register_yolo_dataset(yolo_root, "opt_yolo")
    cfg = {
        "experiment": {"name": "yolo_opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="yolo",
            variant="yolov8n",
            weights_path=str(weights),
        ),
        "export": {"formats": ["onnx", "onnx_int8"]},
        "calibration": {"dataset": {"dataset_id": dataset_id, "split": "val"}},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    loaded = load_optimize_config(path)
    assert isinstance(loaded, DetectOptimizeConfig)
    assert loaded.model.architecture == "yolo"
    assert loaded.calibration.yolo_data_yaml == str(data_yaml.resolve())


def test_load_optimize_config_classifier_int8_with_image_folder(
    tmp_path: Path, catalog_db: Path
):
    from tests.models.conftest import register_folder_dataset

    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    calib_root = tmp_path / "calib"
    (calib_root / "class_a").mkdir(parents=True)
    dataset_id = register_folder_dataset(calib_root, "opt_int8_folder")
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="efficientnet",
            variant="efficientnet_b0",
            num_classes=2,
            weights_path=str(weights),
        ),
        "export": {"formats": ["onnx_int8"]},
        "calibration": {
            "dataset": {"dataset_id": dataset_id, "split": "val"},
            "transforms": {"name": "imagenet_classify", "version": "1"},
            "max_batches": 2,
        },
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    loaded = load_optimize_config(path)
    assert isinstance(loaded, ClassifyOptimizeConfig)
    assert loaded.calibration.dataset is not None
    assert loaded.calibration.dataset.name == "image_folder"
    assert loaded.calibration.max_batches == 2
