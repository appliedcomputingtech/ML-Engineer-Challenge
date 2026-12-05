"""Tests for training config loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from models.training.config import (
    ClassifyTrainConfig,
    DetectTrainConfig,
    load_train_config,
)


def test_load_resnet_sample_config():
    config = load_train_config("configs/train/resnet50_cifar100.yml")
    assert isinstance(config, ClassifyTrainConfig)
    assert config.model.architecture == "resnet"
    assert config.model.variant == "resnet50"
    assert config.data.train_dataset is not None
    assert config.data.train_dataset.name == "cifar100"
    assert config.data.val_dataset is not None
    assert config.data.val_dataset.split == "test"
    assert config.model.freeze.backbone is True
    assert config.data.transforms.recipe == "cifar100_classify"
    assert not config.is_yolo


def test_load_yolo_detect_config(tmp_path: Path):
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("path: .\ntrain: images\nval: images\nnames: {0: obj}\n")
    path = tmp_path / "yolo.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "yolo", "variant": "yolov8n"},
                "data": {"yolo_data_yaml": str(data_yaml), "image_size": 640},
                "train": {"epochs": 2, "amp": True, "yolo_kwargs": {"patience": 5}},
            }
        )
    )
    config = load_train_config(path)
    assert isinstance(config, DetectTrainConfig)
    assert config.is_yolo
    assert config.data.yolo_data_yaml == str(data_yaml)
    assert config.train.amp is True
    assert config.train.yolo_kwargs["patience"] == 5


def test_classifier_config_requires_datasets(tmp_path: Path):
    path = tmp_path / "bad.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "resnet", "variant": "resnet18"},
                "data": {},
            }
        )
    )
    with pytest.raises(ValueError, match="train_dataset"):
        load_train_config(path)


def test_yolo_config_requires_data_yaml(tmp_path: Path):
    path = tmp_path / "bad_yolo.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "yolo", "variant": "yolov8n"},
                "data": {},
            }
        )
    )
    with pytest.raises(ValueError, match="yolo_data_yaml"):
        load_train_config(path)


def test_conflicting_freeze_options_rejected(tmp_path: Path):
    path = tmp_path / "freeze.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {
                    "architecture": "resnet",
                    "variant": "resnet18",
                    "freeze": {"backbone": True, "except_last_n": 2},
                },
                "data": {
                    "train_dataset": {"name": "cifar100", "split": "train"},
                    "val_dataset": {"name": "cifar100", "split": "test"},
                },
            }
        )
    )
    with pytest.raises(ValueError, match="Pass only one"):
        load_train_config(path)


def test_unsupported_architecture_rejected(tmp_path: Path):
    path = tmp_path / "vit.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "vit", "variant": "vit_b"},
                "data": {
                    "train_dataset": {"name": "cifar100", "split": "train"},
                    "val_dataset": {"name": "cifar100", "split": "test"},
                },
            }
        )
    )
    with pytest.raises(ValueError, match="Unsupported architecture"):
        load_train_config(path)


def test_unknown_yolo_variant_rejected(tmp_path: Path):
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("names: {0: obj}\n")
    path = tmp_path / "bad_yolo.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "yolo", "variant": "yoloX"},
                "data": {"yolo_data_yaml": str(data_yaml)},
            }
        )
    )
    with pytest.raises(ValueError, match="Unknown YOLO variant"):
        load_train_config(path)
