"""Tests for training config loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from models.db.seed import (
    CIFAR100_DATASET_ID,
    CIFAR100_TEST_DATASET_ID,
    COCO_SAMPLE_DATASET_ID,
    TINY_IMAGENET_DATASET_ID,
)
from models.training.config import (
    ClassifyTrainConfig,
    DetectTrainConfig,
    load_train_config,
)
from tests.models.conftest import register_catalog_dataset


def test_load_resnet_sample_config(seeded_catalog: dict[str, str]):
    config = load_train_config("configs/train/resnet50_cifar100.yml")
    assert isinstance(config, ClassifyTrainConfig)
    assert config.model.architecture == "resnet"
    assert config.model.variant == "resnet50"
    assert config.data.train_dataset is not None
    assert config.data.train_dataset.name == "cifar100"
    assert config.data.train_dataset.dataset_id == str(CIFAR100_DATASET_ID)
    assert config.data.val_dataset is not None
    assert config.data.val_dataset.split == "test"
    assert config.data.val_dataset.dataset_id == str(CIFAR100_TEST_DATASET_ID)
    assert config.model.freeze.backbone is True
    assert config.data.transforms.name == "cifar100_classify"
    assert config.data.transforms.version == "1"
    assert Path(config.data.transforms.recipe).name == "cifar100_classify.yml"
    assert not config.is_yolo
    assert seeded_catalog["cifar100"] == str(CIFAR100_DATASET_ID)


def test_load_tiny_imagenet_sample_config(seeded_catalog: dict[str, str]):
    config = load_train_config("configs/train/efficientnet_b0_tiny_imagenet.yml")
    assert isinstance(config, ClassifyTrainConfig)
    assert config.data.train_dataset is not None
    assert config.data.train_dataset.dataset_id == str(TINY_IMAGENET_DATASET_ID)
    assert seeded_catalog["tiny_imagenet"] == str(TINY_IMAGENET_DATASET_ID)


def test_load_yolo_detect_config(catalog_db: Path, tmp_path: Path):
    root = tmp_path / "yolo_ds"
    dataset_id = register_catalog_dataset(
        slug="yolo_local",
        format="yolo",
        root=root,
        num_classes=1,
    )
    path = tmp_path / "yolo.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "yolo", "variant": "yolov8n"},
                "data": {"dataset_id": dataset_id, "image_size": 640},
                "train": {"epochs": 2, "amp": True, "yolo_kwargs": {"patience": 5}},
            }
        )
    )
    config = load_train_config(path)
    assert isinstance(config, DetectTrainConfig)
    assert config.is_yolo
    assert config.data.dataset_id == dataset_id
    assert config.data.yolo_data_yaml == str((root / "data.yaml").resolve())
    assert config.train.amp is True
    assert config.train.yolo_kwargs["patience"] == 5


def test_load_yolo_sample_config(seeded_catalog: dict[str, str]):
    config = load_train_config("configs/train/yolov8n_coco_sample.yml")
    assert isinstance(config, DetectTrainConfig)
    assert config.data.dataset_id == str(COCO_SAMPLE_DATASET_ID)
    assert Path(config.data.yolo_data_yaml).name == "data.yaml"
    assert seeded_catalog["coco_sample"] == str(COCO_SAMPLE_DATASET_ID)


def test_classifier_config_requires_datasets(tmp_path: Path):
    path = tmp_path / "bad.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "resnet", "variant": "resnet18"},
                "data": {
                    "transforms": {"name": "cifar100_classify", "version": "1"},
                },
            }
        )
    )
    with pytest.raises(ValueError, match="train_dataset"):
        load_train_config(path)


def test_classifier_config_requires_dataset_id(tmp_path: Path):
    path = tmp_path / "split_only.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "resnet", "variant": "resnet18"},
                "data": {
                    "train_dataset": {"split": "train"},
                    "val_dataset": {"split": "test"},
                    "transforms": {"name": "cifar100_classify", "version": "1"},
                },
            }
        )
    )
    with pytest.raises(ValueError, match="dataset_id"):
        load_train_config(path)


def test_classifier_name_key_rejected(tmp_path: Path):
    path = tmp_path / "name_only.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "resnet", "variant": "resnet18"},
                "data": {
                    "train_dataset": {"name": "cifar100", "split": "train"},
                    "val_dataset": {"name": "cifar100", "split": "test"},
                },
            }
        )
    )
    with pytest.raises(ValueError, match="Unknown config key"):
        load_train_config(path)


def test_yolo_config_requires_dataset_id(tmp_path: Path):
    path = tmp_path / "bad_yolo.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "yolo", "variant": "yolov8n"},
                "data": {},
            }
        )
    )
    with pytest.raises(ValueError, match="dataset_id"):
        load_train_config(path)


def test_conflicting_freeze_options_rejected(catalog_db: Path, tmp_path: Path):
    dataset_id = register_catalog_dataset(
        slug="cifar_freeze",
        format="cifar100",
        root=tmp_path / "cifar",
        num_classes=100,
    )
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
                    "train_dataset": {"dataset_id": dataset_id, "split": "train"},
                    "val_dataset": {"dataset_id": dataset_id, "split": "test"},
                    "transforms": {"name": "cifar100_classify", "version": "1"},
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


def test_unknown_classify_data_key_rejected(tmp_path: Path):
    path = tmp_path / "unknown.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "resnet", "variant": "resnet18"},
                "data": {
                    "foo": 1,
                    "train_dataset": {
                        "dataset_id": "00000000-0000-0000-0000-000000000001",
                        "split": "train",
                    },
                    "val_dataset": {
                        "dataset_id": "00000000-0000-0000-0000-000000000001",
                        "split": "test",
                    },
                },
            }
        )
    )
    with pytest.raises(ValueError, match="Unknown config key"):
        load_train_config(path)


def test_unknown_nested_freeze_key_rejected(tmp_path: Path):
    path = tmp_path / "freeze_unknown.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {
                    "architecture": "resnet",
                    "variant": "resnet18",
                    "freeze": {"backbone": True, "layers": 2},
                },
                "data": {
                    "train_dataset": {
                        "dataset_id": "00000000-0000-0000-0000-000000000001",
                        "split": "train",
                    },
                    "val_dataset": {
                        "dataset_id": "00000000-0000-0000-0000-000000000001",
                        "split": "test",
                    },
                },
            }
        )
    )
    with pytest.raises(ValueError, match="model.freeze"):
        load_train_config(path)


def test_unknown_yolo_data_key_rejected(tmp_path: Path):
    path = tmp_path / "yolo_unknown.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "yolo", "variant": "yolov8n"},
                "data": {
                    "dataset_id": "00000000-0000-0000-0000-000000000002",
                    "foo": True,
                },
            }
        )
    )
    with pytest.raises(ValueError, match="Unknown config key"):
        load_train_config(path)


def test_unknown_top_level_key_rejected(tmp_path: Path):
    path = tmp_path / "top_unknown.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "resnet", "variant": "resnet18"},
                "optimizer": {"lr": 0.1},
            }
        )
    )
    with pytest.raises(ValueError, match="Unknown config key"):
        load_train_config(path)


def test_unknown_yolo_variant_rejected(catalog_db: Path, tmp_path: Path):
    dataset_id = register_catalog_dataset(
        slug="yolo_bad_variant",
        format="yolo",
        root=tmp_path / "yolo_bad",
    )
    path = tmp_path / "bad_yolo.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "yolo", "variant": "yoloX"},
                "data": {"dataset_id": dataset_id},
            }
        )
    )
    with pytest.raises(ValueError, match="Unknown YOLO variant"):
        load_train_config(path)
