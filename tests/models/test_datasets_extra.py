"""Image-folder datasets, transform edge cases, and trainer helpers."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import yaml
from PIL import Image

from models.data.datasets import build_dataset, infer_num_classes
from models.data.transforms import load_transform_recipe
from models.training.classifier_trainer import build_optimizer, resolve_device, set_seed
from models.training.config import load_train_config
from tests.models.conftest import TinyClassifier, publish_transform_recipe


def test_image_folder_and_infer_num_classes(tmp_path: Path):
    for cls in ("a", "b"):
        d = tmp_path / cls
        d.mkdir()
        Image.new("RGB", (16, 16), color="red").save(d / "0.jpg")
    ds = build_dataset("image_folder", "train", root=str(tmp_path), transform=None)
    assert infer_num_classes(ds) == 2
    image, label = ds[0]
    assert label in {0, 1}


def test_infer_num_classes_fallbacks():
    class OnlyIdx:
        class_to_idx = {"a": 0, "b": 1}

    assert infer_num_classes(OnlyIdx()) == 2

    class OnlyTargets:
        targets = [0, 2, 1]

    assert infer_num_classes(OnlyTargets()) == 3

    class Empty:
        pass

    with pytest.raises(ValueError, match="Could not infer"):
        infer_num_classes(Empty())


def test_albumentations_accepts_grayscale_numpy():
    pair = load_transform_recipe("imagenet_classify", image_size=32)
    gray = np.zeros((40, 40), dtype=np.uint8)
    out = pair.val(gray)
    assert tuple(out.shape) == (3, 32, 32)


def test_transform_recipe_rejects_bad_steps(tmp_path: Path):
    bad = tmp_path / "bad.yml"
    bad.write_text(
        yaml.dump({"train": "not-a-list", "val": [{"Resize": {"height": 8, "width": 8}}]})
    )
    with pytest.raises(ValueError, match="must be a list"):
        load_transform_recipe(bad, image_size=8)


def test_build_optimizer_sgd_and_resolve_device(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
):
    # Minimal valid classifier config reused for optimizer construction helpers.
    for cls in ("a", "b"):
        d = tmp_path / "data" / cls
        d.mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(d / "0.jpg")
    publish_transform_recipe(
        tmp_path,
        monkeypatch,
        {
            "name": "folder_opt",
            "version": "1",
            "train": [
                {"Resize": {"height": 8, "width": 8}},
                {"Normalize": {"mean": [0, 0, 0], "std": [1, 1, 1]}},
                {"ToTensorV2": {}},
            ],
            "val": [
                {"Resize": {"height": 8, "width": 8}},
                {"Normalize": {"mean": [0, 0, 0], "std": [1, 1, 1]}},
                {"ToTensorV2": {}},
            ],
        },
    )
    from tests.models.conftest import register_catalog_dataset

    dataset_id = register_catalog_dataset(
        slug="folder_opt",
        format="image_folder",
        root=tmp_path / "data",
        num_classes=2,
    )
    cfg_path = tmp_path / "c.yml"
    cfg_path.write_text(
        yaml.dump(
            {
                "experiment": {"device": "cpu"},
                "model": {
                    "architecture": "resnet",
                    "variant": "resnet18",
                    "pretrained": False,
                },
                "data": {
                    "train_dataset": {
                        "dataset_id": dataset_id,
                    },
                    "val_dataset": {
                        "dataset_id": dataset_id,
                    },
                    "image_size": 8,
                    "transforms": {"name": "folder_opt", "version": "1"},
                },
                "train": {
                    "epochs": 1,
                    "optimizer": {"name": "sgd", "lr": 0.01, "momentum": 0.9},
                    "scheduler": {"name": "none"},
                    "mixed_precision": {"enabled": False},
                },
            }
        )
    )
    config = load_train_config(cfg_path)
    model = TinyClassifier(num_classes=2)
    opt = build_optimizer(model, config)
    assert opt.__class__.__name__ == "SGD"

    model.freeze()
    with pytest.raises(RuntimeError, match="No trainable parameters"):
        build_optimizer(model, config)

    with patch("torch.cuda.is_available", return_value=False):
        assert resolve_device("auto").type == "cpu"
    assert resolve_device("cpu").type == "cpu"
    set_seed(0, deterministic=True)
