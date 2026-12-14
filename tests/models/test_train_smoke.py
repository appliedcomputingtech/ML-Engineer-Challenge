"""Smoke tests for the classification training loop and CLI."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from PIL import Image

from models.train import main
from models.training.classifier_trainer import train_classifier
from models.training.config import load_train_config
from tests.models.conftest import register_catalog_dataset


def _make_image_folder(root: Path, classes=("cat", "dog"), per_class: int = 4) -> Path:
    for cls in classes:
        class_dir = root / cls
        class_dir.mkdir(parents=True)
        for i in range(per_class):
            Image.new("RGB", (48, 48), color=(i * 20 % 255, 40, 80)).save(
                class_dir / f"{i}.jpg"
            )
    return root


def _write_minimal_recipe(path: Path) -> Path:
    path.write_text(
        yaml.dump(
            {
                "image_size": 64,
                "train": [
                    {"Resize": {"height": "$IMAGE_SIZE", "width": "$IMAGE_SIZE"}},
                    {
                        "Normalize": {
                            "mean": [0.5, 0.5, 0.5],
                            "std": [0.5, 0.5, 0.5],
                        }
                    },
                    {"ToTensorV2": {}},
                ],
                "val": [
                    {"Resize": {"height": "$IMAGE_SIZE", "width": "$IMAGE_SIZE"}},
                    {
                        "Normalize": {
                            "mean": [0.5, 0.5, 0.5],
                            "std": [0.5, 0.5, 0.5],
                        }
                    },
                    {"ToTensorV2": {}},
                ],
            }
        )
    )
    return path


def _write_train_config(
    path: Path,
    *,
    train_dataset_id: str,
    val_dataset_id: str,
    recipe: Path,
    output_dir: Path,
) -> Path:
    payload = {
        "experiment": {
            "name": "smoke",
            "output_dir": str(output_dir),
            "device": "cpu",
            "seed": 0,
            "deterministic": True,
        },
        "model": {
            "architecture": "resnet",
            "variant": "resnet18",
            "num_classes": 2,
            "pretrained": False,
            "freeze": {"backbone": True},
        },
        "data": {
            "train_dataset": {
                "dataset_id": train_dataset_id,
                "split": "train",
            },
            "val_dataset": {
                "dataset_id": val_dataset_id,
                "split": "val",
            },
            "image_size": 64,
            "num_workers": 0,
            "transforms": {"recipe": str(recipe)},
        },
        "train": {
            "epochs": 1,
            "batch_size": 2,
            "optimizer": {"name": "sgd", "lr": 0.01, "momentum": 0.9},
            "scheduler": {"name": "step", "step_size": 1, "gamma": 0.5},
            "mixed_precision": {"enabled": False},
            "grad_clip": {"enabled": True, "max_norm": 1.0},
            "early_stopping": {
                "patience": 2,
                "monitor": "val_accuracy",
                "mode": "max",
            },
        },
        "logging": {"log_every_n_steps": 1},
    }
    path.write_text(yaml.dump(payload))
    return path


@pytest.fixture
def smoke_paths(tmp_path: Path, catalog_db: Path):
    train_root = _make_image_folder(tmp_path / "train")
    val_root = _make_image_folder(tmp_path / "val")
    train_id = register_catalog_dataset(
        slug="smoke_train",
        format="image_folder",
        root=train_root,
        num_classes=2,
    )
    val_id = register_catalog_dataset(
        slug="smoke_val",
        format="image_folder",
        root=val_root,
        num_classes=2,
    )
    recipe = _write_minimal_recipe(tmp_path / "recipe.yml")
    output_dir = tmp_path / "out"
    config_path = _write_train_config(
        tmp_path / "train.yml",
        train_dataset_id=train_id,
        val_dataset_id=val_id,
        recipe=recipe,
        output_dir=output_dir,
    )
    return config_path, output_dir


def test_train_classifier_one_epoch_writes_artifacts(smoke_paths):
    config_path, output_dir = smoke_paths
    config = load_train_config(config_path)
    summary = train_classifier(config)

    assert Path(summary["best_checkpoint"]).exists()
    assert Path(summary["last_checkpoint"]).exists()
    assert (output_dir / "metrics.json").exists()
    assert (output_dir / "config.yml").exists()
    assert (output_dir / "transforms_recipe.yml").exists()
    assert summary["history"]
    assert "val_accuracy" in summary["history"][0]


def test_early_stopping_stops_when_monitor_plateaus(smoke_paths):
    config_path, _ = smoke_paths
    config = load_train_config(config_path)
    config.train.epochs = 3
    assert config.train.early_stopping is not None
    config.train.early_stopping.patience = 1
    metrics = iter(
        [
            {"val_loss": 1.0, "val_accuracy": 0.9},
            {"val_loss": 1.0, "val_accuracy": 0.5},
            {"val_loss": 1.0, "val_accuracy": 0.4},
        ]
    )
    with patch(
        "models.training.classifier_trainer.evaluate",
        side_effect=lambda *a, **k: next(metrics),
    ):
        summary = train_classifier(config)
    assert len(summary["history"]) == 2


def test_train_cli_dispatches_classifier(smoke_paths):
    config_path, _ = smoke_paths
    fake_tracking = type(
        "T",
        (),
        {
            "run_id": "r",
            "model_uri": "models:/smoke/1",
            "registered_name": "smoke",
            "version": "1",
        },
    )()
    with (
        patch("models.train.train_classifier") as mock_train,
        patch(
            "models.train.log_and_register_train",
            return_value=fake_tracking,
        ) as mock_log,
    ):
        mock_train.return_value = {
            "output_dir": "/tmp/out",
            "best_checkpoint": "/tmp/out/best.pt",
            "history": [{"epoch": 1}],
        }
        assert main(["--config", str(config_path), "--allow-dirty"]) == 0
        mock_train.assert_called_once()
        mock_log.assert_called_once()


def test_train_cli_dispatches_yolo(tmp_path: Path, catalog_db: Path):
    dataset_id = register_catalog_dataset(
        slug="yolo_smoke",
        format="yolo",
        root=tmp_path / "yolo_ds",
    )
    config_path = tmp_path / "yolo.yml"
    config_path.write_text(
        yaml.dump(
            {
                "experiment": {
                    "name": "yolo_smoke",
                    "output_dir": str(tmp_path / "out"),
                },
                "model": {"architecture": "yolo", "variant": "yolov8n"},
                "data": {"dataset_id": dataset_id},
                "train": {"epochs": 1, "amp": False},
                "logging": {},
            }
        )
    )
    fake_tracking = type(
        "T",
        (),
        {
            "run_id": "r",
            "model_uri": "models:/yolo_smoke/1",
            "registered_name": "yolo_smoke",
            "version": "1",
        },
    )()
    with (
        patch("models.train.train_yolo") as mock_train,
        patch(
            "models.train.log_and_register_train",
            return_value=fake_tracking,
        ),
    ):
        mock_train.return_value = {
            "output_dir": str(tmp_path / "out"),
            "best_checkpoint": str(tmp_path / "out" / "best.pt"),
        }
        assert main(["--config", str(config_path), "--allow-dirty"]) == 0
        mock_train.assert_called_once()
