"""Load-time validation coverage for training configs."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from models.training.config import load_train_config


def _write(path: Path, payload: dict) -> Path:
    path.write_text(yaml.dump(payload))
    return path


def _base_classifier(**overrides) -> dict:
    payload = {
        "experiment": {"name": "t", "device": "cpu"},
        "model": {"architecture": "resnet", "variant": "resnet18"},
        "data": {
            "train_dataset": {
                "name": "cifar100",
                "root": "datasets/cifar-100-python",
                "split": "train",
            },
            "val_dataset": {
                "name": "cifar100",
                "root": "datasets/cifar-100-python",
                "split": "test",
            },
            "image_size": 32,
            "transforms": {"recipe": "cifar100_classify"},
        },
        "train": {
            "epochs": 2,
            "batch_size": 8,
            "optimizer": {"name": "adamw", "lr": 1e-3},
            "scheduler": {"name": "none"},
            "mixed_precision": {"enabled": False},
            "grad_clip": {"enabled": False, "max_norm": 1.0},
        },
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(payload.get(key), dict):
            payload[key] = {**payload[key], **value}
        else:
            payload[key] = value
    return payload


@pytest.mark.skipif(
    not Path("datasets/cifar-100-python").exists(),
    reason="CIFAR-100 not downloaded",
)
def test_valid_minimal_classifier_config(tmp_path: Path):
    path = _write(tmp_path / "ok.yml", _base_classifier())
    config = load_train_config(path)
    assert config.model.variant == "resnet18"


@pytest.mark.skipif(
    not Path("datasets/cifar-100-python").exists(),
    reason="CIFAR-100 not downloaded",
)
def test_unknown_variant_rejected(tmp_path: Path):
    path = _write(
        tmp_path / "bad_variant.yml",
        _base_classifier(model={"architecture": "resnet", "variant": "resnet999"}),
    )
    with pytest.raises(ValueError, match="Unknown ResNet variant"):
        load_train_config(path)


@pytest.mark.skipif(
    not Path("datasets/cifar-100-python").exists(),
    reason="CIFAR-100 not downloaded",
)
def test_bad_device_rejected(tmp_path: Path):
    path = _write(
        tmp_path / "bad_device.yml",
        _base_classifier(experiment={"name": "t", "device": "tpu"}),
    )
    with pytest.raises(ValueError, match="Unsupported device"):
        load_train_config(path)


@pytest.mark.skipif(
    not Path("datasets/cifar-100-python").exists(),
    reason="CIFAR-100 not downloaded",
)
def test_missing_dataset_root_rejected(tmp_path: Path):
    path = _write(
        tmp_path / "bad_root.yml",
        _base_classifier(
            data={
                "train_dataset": {
                    "name": "cifar100",
                    "root": str(tmp_path / "missing"),
                    "split": "train",
                },
                "val_dataset": {
                    "name": "cifar100",
                    "root": "datasets/cifar-100-python",
                    "split": "test",
                },
                "transforms": {"recipe": "cifar100_classify"},
            }
        ),
    )
    with pytest.raises(FileNotFoundError, match="Dataset root not found"):
        load_train_config(path)


@pytest.mark.skipif(
    not Path("datasets/cifar-100-python").exists(),
    reason="CIFAR-100 not downloaded",
)
def test_bad_split_rejected(tmp_path: Path):
    path = _write(
        tmp_path / "bad_split.yml",
        _base_classifier(
            data={
                "train_dataset": {
                    "name": "cifar100",
                    "root": "datasets/cifar-100-python",
                    "split": "holdout",
                },
                "val_dataset": {
                    "name": "cifar100",
                    "root": "datasets/cifar-100-python",
                    "split": "test",
                },
                "transforms": {"recipe": "cifar100_classify"},
            }
        ),
    )
    with pytest.raises(ValueError, match="cifar100 train split"):
        load_train_config(path)


@pytest.mark.skipif(
    not Path("datasets/cifar-100-python").exists(),
    reason="CIFAR-100 not downloaded",
)
def test_missing_transform_recipe_rejected(tmp_path: Path):
    path = _write(
        tmp_path / "bad_recipe.yml",
        _base_classifier(
            data={
                "train_dataset": {
                    "name": "cifar100",
                    "root": "datasets/cifar-100-python",
                    "split": "train",
                },
                "val_dataset": {
                    "name": "cifar100",
                    "root": "datasets/cifar-100-python",
                    "split": "test",
                },
                "transforms": {"recipe": "not_a_real_recipe"},
            }
        ),
    )
    with pytest.raises(FileNotFoundError, match="Transform recipe not found"):
        load_train_config(path)


@pytest.mark.skipif(
    not Path("datasets/cifar-100-python").exists(),
    reason="CIFAR-100 not downloaded",
)
def test_bad_optimizer_and_epochs_rejected(tmp_path: Path):
    path = _write(
        tmp_path / "bad_opt.yml",
        _base_classifier(
            train={
                "epochs": 0,
                "batch_size": 8,
                "optimizer": {"name": "rmsprop", "lr": 1e-3},
                "scheduler": {"name": "none"},
            }
        ),
    )
    with pytest.raises(ValueError, match="train.epochs must be > 0"):
        load_train_config(path)

    path2 = _write(
        tmp_path / "bad_opt2.yml",
        _base_classifier(
            train={
                "epochs": 2,
                "batch_size": 8,
                "optimizer": {"name": "rmsprop", "lr": 1e-3},
                "scheduler": {"name": "none"},
            }
        ),
    )
    with pytest.raises(ValueError, match="Unsupported optimizer"):
        load_train_config(path2)


@pytest.mark.skipif(
    not Path("datasets/cifar-100-python").exists(),
    reason="CIFAR-100 not downloaded",
)
def test_bad_early_stopping_monitor_rejected(tmp_path: Path):
    path = _write(
        tmp_path / "bad_monitor.yml",
        _base_classifier(
            train={
                "epochs": 2,
                "batch_size": 8,
                "optimizer": {"name": "adamw", "lr": 1e-3},
                "scheduler": {"name": "none"},
                "early_stopping": {
                    "patience": 1,
                    "monitor": "f1_score",
                    "mode": "max",
                },
            }
        ),
    )
    with pytest.raises(ValueError, match="early_stopping.monitor"):
        load_train_config(path)


def test_missing_weights_path_rejected(tmp_path: Path):
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("names: {0: obj}\n")
    payload = {
        "model": {
            "architecture": "yolo",
            "variant": "yolov8n",
            "weights_path": str(tmp_path / "missing.pt"),
        },
        "data": {"yolo_data_yaml": str(data_yaml)},
        "train": {"epochs": 1},
    }
    path = _write(tmp_path / "bad_weights.yml", payload)
    with pytest.raises(FileNotFoundError, match="weights_path not found"):
        load_train_config(path)
