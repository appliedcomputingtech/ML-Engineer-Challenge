"""Tests for YOLO trainer wiring (Ultralytics mocked)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

from models.training.config import load_train_config
from models.training.yolo_trainer import resolve_yolo_device, train_yolo


def test_resolve_yolo_device_variants():
    assert resolve_yolo_device("cpu") == "cpu"
    assert resolve_yolo_device("cuda") == 0
    assert resolve_yolo_device("cuda:1") == 1
    with patch("torch.cuda.is_available", return_value=False):
        assert resolve_yolo_device("auto") == "cpu"


def test_train_yolo_forwards_config(tmp_path: Path):
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("path: .\ntrain: images\nval: images\nnames: {0: obj}\n")
    config_path = tmp_path / "train.yml"
    output_dir = tmp_path / "artifacts"
    config_path.write_text(
        yaml.dump(
            {
                "experiment": {
                    "name": "yolo_smoke",
                    "output_dir": str(output_dir),
                    "device": "cpu",
                    "seed": 7,
                },
                "model": {"architecture": "yolo", "variant": "yolov8n"},
                "data": {
                    "yolo_data_yaml": str(data_yaml),
                    "image_size": 320,
                    "num_workers": 0,
                },
                "train": {
                    "epochs": 2,
                    "batch_size": 4,
                    "amp": False,
                    "yolo_kwargs": {"patience": 3},
                },
            }
        )
    )
    config = load_train_config(config_path)

    mock_model = MagicMock()
    mock_model.train.return_value = {"ok": True}
    with patch("models.training.yolo_trainer.YoloModel", return_value=mock_model):
        summary = train_yolo(config)

    mock_model.train.assert_called_once()
    kwargs = mock_model.train.call_args.kwargs
    assert kwargs["data_yaml"] == str(data_yaml.resolve())
    assert "data" not in kwargs
    assert kwargs["epochs"] == 2
    assert kwargs["imgsz"] == 320
    assert kwargs["batch"] == 4
    assert kwargs["amp"] is False
    assert kwargs["patience"] == 3
    assert kwargs["seed"] == 7
    assert (output_dir / "config.yml").exists()
    assert (output_dir / "data.yaml").exists()
    assert (output_dir / "metrics.json").exists()
    assert "best_checkpoint" in summary
    metrics = json.loads((output_dir / "metrics.json").read_text())
    assert metrics["best_checkpoint"].endswith("best.pt")
    assert metrics["last_checkpoint"].endswith("last.pt")
    assert "ultralytics_results" in metrics


def test_train_yolo_requires_data_yaml(tmp_path: Path):
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("path: .\ntrain: images\nval: images\nnames: {0: obj}\n")
    config_path = tmp_path / "train.yml"
    config_path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "yolo", "variant": "yolov8n"},
                "data": {"yolo_data_yaml": str(data_yaml)},
                "train": {"epochs": 1},
            }
        )
    )
    config = load_train_config(config_path)
    config.data.yolo_data_yaml = ""
    with pytest.raises(ValueError, match="yolo_data_yaml"):
        train_yolo(config)
