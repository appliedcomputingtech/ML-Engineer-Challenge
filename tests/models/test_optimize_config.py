"""Tests for optimize config loading and TensorRT probe helpers."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from models.optimization.config import (
    ClassifyOptimizeConfig,
    DetectOptimizeConfig,
    load_optimize_config,
)
from models.optimization.tensorrt_utils import (
    probe_tensorrt,
    tensorrt_environment_metadata,
)


def _write_optimize_yaml(path: Path, payload: dict) -> Path:
    path.write_text(yaml.safe_dump(payload))
    return path


def test_load_optimize_config_classifier_onnx_only(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": {
            "architecture": "efficientnet",
            "variant": "efficientnet_b0",
            "num_classes": 10,
            "weights_path": str(weights),
        },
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


def test_load_optimize_config_requires_calib_dataset_for_int8(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": {
            "architecture": "resnet",
            "variant": "resnet18",
            "num_classes": 10,
            "weights_path": str(weights),
        },
        "export": {"formats": ["onnx_int8"]},
        "calibration": {},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(ValueError, match="calibration.dataset"):
        load_optimize_config(path)


def test_load_optimize_config_missing_weights_file(tmp_path: Path):
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": {
            "architecture": "efficientnet",
            "variant": "efficientnet_b0",
            "num_classes": 10,
            "weights_path": str(tmp_path / "missing.pt"),
        },
        "export": {"formats": ["onnx"]},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(FileNotFoundError, match="weights_path"):
        load_optimize_config(path)


def test_load_optimize_config_omitted_weights_uses_pretrained(tmp_path: Path):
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
    loaded = load_optimize_config(path)
    assert isinstance(loaded, ClassifyOptimizeConfig)
    assert loaded.model.weights_path is None


def test_load_optimize_config_omitted_weights_prefers_output_best_pt(
    tmp_path: Path,
):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    best = out_dir / "best.pt"
    best.write_bytes(b"ckpt")
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(out_dir)},
        "model": {
            "architecture": "resnet",
            "variant": "resnet18",
            "num_classes": 10,
        },
        "export": {"formats": ["onnx"]},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    loaded = load_optimize_config(path)
    assert isinstance(loaded, ClassifyOptimizeConfig)
    assert loaded.model.weights_path == str(best.resolve())


def test_load_optimize_config_null_weights_uses_pretrained(tmp_path: Path):
    cfg = {
        "experiment": {"name": "yolo_opt", "output_dir": str(tmp_path / "out")},
        "model": {
            "architecture": "yolo",
            "variant": "yolov8n",
            "weights_path": None,
        },
        "export": {"formats": ["onnx"]},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    loaded = load_optimize_config(path)
    assert isinstance(loaded, DetectOptimizeConfig)
    assert loaded.model.weights_path is None


def test_load_optimize_config_yolo_requires_data_yaml_for_int8(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = {
        "experiment": {"name": "yolo_opt", "output_dir": str(tmp_path / "out")},
        "model": {
            "architecture": "yolo",
            "variant": "yolov8n",
            "weights_path": str(weights),
        },
        "export": {"formats": ["onnx_int8"]},
        "calibration": {},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(ValueError, match="yolo_data_yaml"):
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
        "model": {
            "architecture": "efficientnet",
            "variant": "efficientnet_b0",
            "num_classes": 10,
            "weights_path": str(weights),
        },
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
        "model": {
            "architecture": "resnet",
            "variant": "resnet18",
            "weights_path": str(weights),
        },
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
        "model": {
            "architecture": "efficientnet",
            "variant": "efficientnet_b0",
            "num_classes": 10,
            "weights_path": str(weights),
        },
        "export": {"formats": ["onnx"], "image_size": 0},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(ValueError, match="image_size"):
        load_optimize_config(path)


def test_load_optimize_config_yolo_int8_with_data_yaml(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("path: .\ntrain: images\nval: images\nnames: {0: a}\n")
    cfg = {
        "experiment": {"name": "yolo_opt", "output_dir": str(tmp_path / "out")},
        "model": {
            "architecture": "yolo",
            "variant": "yolov8n",
            "weights_path": str(weights),
        },
        "export": {"formats": ["onnx", "onnx_int8"]},
        "calibration": {"yolo_data_yaml": str(data_yaml)},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    loaded = load_optimize_config(path)
    assert isinstance(loaded, DetectOptimizeConfig)
    assert loaded.model.architecture == "yolo"
    assert loaded.calibration.yolo_data_yaml == str(data_yaml.resolve())


def test_load_optimize_config_classifier_int8_with_image_folder(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    calib_root = tmp_path / "calib"
    (calib_root / "class_a").mkdir(parents=True)
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": {
            "architecture": "efficientnet",
            "variant": "efficientnet_b0",
            "num_classes": 2,
            "weights_path": str(weights),
        },
        "export": {"formats": ["onnx_int8"]},
        "calibration": {
            "dataset": {
                "name": "image_folder",
                "root": str(calib_root),
                "split": "val",
            },
            "transforms_recipe": "imagenet_classify",
            "max_batches": 2,
        },
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    loaded = load_optimize_config(path)
    assert isinstance(loaded, ClassifyOptimizeConfig)
    assert loaded.calibration.dataset is not None
    assert loaded.calibration.dataset.name == "image_folder"
    assert loaded.calibration.max_batches == 2
