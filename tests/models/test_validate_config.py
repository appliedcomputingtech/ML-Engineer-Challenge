"""Tests for validate YAML loading."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from models.validation.config import (
    ClassifyValidateConfig,
    apply_model_uri_override,
    load_validate_config,
)


def _write_image_folder(root: Path) -> Path:
    for cls in ("a", "b"):
        d = root / cls
        d.mkdir(parents=True)
        # Minimal valid PNG via torchvision-friendly path: write raw then use PIL
        from PIL import Image

        Image.new("RGB", (32, 32), color=(128, 64, 32)).save(d / "0.png")
        Image.new("RGB", (32, 32), color=(10, 20, 30)).save(d / "1.png")
    return root


def test_load_classify_validate_config(tmp_path: Path):
    data_root = _write_image_folder(tmp_path / "images")
    cfg_path = tmp_path / "validate.yml"
    cfg_path.write_text(
        yaml.dump(
            {
                "experiment": {
                    "name": "val_test",
                    "output_dir": str(tmp_path / "out"),
                },
                "model": {
                    "architecture": "efficientnet",
                    "variant": "efficientnet_b0",
                    "num_classes": 2,
                    "mlflow_model_name": "demo",
                },
                "artifacts": ["pytorch"],
                "eval": {
                    "dataset": {
                        "name": "image_folder",
                        "root": str(data_root),
                        "split": "val",
                    },
                    "transforms": {"name": "imagenet_classify", "version": "1"},
                    "image_size": 64,
                    "batch_size": 2,
                    "max_batches": 1,
                },
                "gates": {"min_top1": 0.0},
                "promote_production_ready": False,
            }
        )
    )
    config = load_validate_config(cfg_path)
    assert isinstance(config, ClassifyValidateConfig)
    assert config.model.mlflow_model_name == "demo"
    assert config.artifacts[0] == "pytorch"
    assert config.gates.min_top1 == 0.0
    assert config.promote_production_ready is False


def test_promote_requires_pinned_model_identity(tmp_path: Path):
    data_root = _write_image_folder(tmp_path / "images")
    cfg_path = tmp_path / "unpinned.yml"
    cfg_path.write_text(
        yaml.dump(
            {
                "experiment": {"name": "x", "output_dir": str(tmp_path / "o")},
                "model": {
                    "architecture": "resnet",
                    "variant": "resnet18",
                    "num_classes": 2,
                    "mlflow_model_name": "demo",
                },
                "eval": {
                    "dataset": {
                        "name": "image_folder",
                        "root": str(data_root),
                        "split": "val",
                    },
                    "transforms": {"name": "imagenet_classify", "version": "1"},
                },
                "promote_production_ready": True,
            }
        )
    )
    with pytest.raises(ValueError, match="pinned model identity"):
        load_validate_config(cfg_path)


def test_load_requires_mlflow_identity(tmp_path: Path):
    data_root = _write_image_folder(tmp_path / "images")
    cfg_path = tmp_path / "bad.yml"
    cfg_path.write_text(
        yaml.dump(
            {
                "experiment": {"name": "x", "output_dir": str(tmp_path / "o")},
                "model": {
                    "architecture": "resnet",
                    "variant": "resnet18",
                    "num_classes": 2,
                },
                "eval": {
                    "dataset": {
                        "name": "image_folder",
                        "root": str(data_root),
                        "split": "val",
                    }
                },
            }
        )
    )
    with pytest.raises(ValueError, match="mlflow_model"):
        load_validate_config(cfg_path)


def test_apply_model_uri_override(tmp_path: Path):
    data_root = _write_image_folder(tmp_path / "images")
    cfg_path = tmp_path / "validate.yml"
    cfg_path.write_text(
        yaml.dump(
            {
                "experiment": {"name": "v", "output_dir": str(tmp_path / "o")},
                "model": {
                    "architecture": "efficientnet",
                    "variant": "efficientnet_b0",
                    "num_classes": 2,
                    "mlflow_model_name": "demo",
                    "mlflow_model_version": "1",
                },
                "eval": {
                    "dataset": {
                        "name": "image_folder",
                        "root": str(data_root),
                        "split": "val",
                    },
                    "transforms": {"name": "imagenet_classify", "version": "1"},
                },
            }
        )
    )
    config = load_validate_config(cfg_path)
    overridden = apply_model_uri_override(config, "models:/demo/1")
    assert overridden.model.mlflow_model_uri == "models:/demo/1"
    assert overridden.model.mlflow_model_name is None
