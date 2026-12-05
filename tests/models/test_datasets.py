"""Tests for dataset builders and Tiny ImageNet val parsing."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from models.data.dataloaders import build_dataloaders
from models.data.datasets import (
    TinyImageNetTrain,
    TinyImageNetVal,
    build_dataset,
    resolve_dataset_root,
)

CIFAR_ROOT = Path("datasets/cifar-100-python")
TINY_ROOT = Path("datasets/tiny-imagenet-200/tiny-imagenet-200")


@pytest.mark.skipif(not CIFAR_ROOT.exists(), reason="CIFAR-100 not downloaded")
def test_cifar100_train_and_test_loaders():
    loaders = build_dataloaders(
        train_spec={"name": "cifar100", "root": str(CIFAR_ROOT), "split": "train"},
        val_spec={"name": "cifar100", "root": str(CIFAR_ROOT), "split": "test"},
        batch_size=8,
        num_workers=0,
        image_size=32,
        transforms_recipe="cifar100_classify",
    )
    images, labels = next(iter(loaders.train))
    assert images.shape[0] == 8
    assert images.shape[1] == 3
    assert loaders.num_classes == 100
    assert labels.shape[0] == 8


@pytest.mark.skipif(not TINY_ROOT.exists(), reason="Tiny ImageNet not downloaded")
def test_tiny_imagenet_train_val_and_label_alignment():
    train_ds = build_dataset("tiny_imagenet", "train", root=str(TINY_ROOT), transform=None)
    val_ds = build_dataset("tiny_imagenet", "val", root=str(TINY_ROOT), transform=None)
    assert len(train_ds) > 0
    assert len(val_ds) > 0
    assert train_ds.class_to_idx == val_ds.class_to_idx


def test_tiny_imagenet_val_from_annotations(tmp_path: Path):
    root = tmp_path / "tiny-imagenet-200"
    train = root / "train" / "n00000001" / "images"
    train.mkdir(parents=True)
    Image.new("RGB", (16, 16), color="red").save(train / "a.JPEG")

    val_images = root / "val" / "images"
    val_images.mkdir(parents=True)
    Image.new("RGB", (16, 16), color="blue").save(val_images / "val_0.JPEG")
    (root / "wnids.txt").write_text("n00000001\n")
    (root / "val" / "val_annotations.txt").write_text(
        "val_0.JPEG\tn00000001\t0\t0\t16\t16\n"
    )

    ds = TinyImageNetVal(root)
    assert len(ds) == 1
    image, label = ds[0]
    assert label == 0
    assert image.size == (16, 16)


def test_resolve_dataset_root_missing(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        resolve_dataset_root("cifar100", root=str(tmp_path / "missing"))


def test_resolve_dataset_root_unknown_without_root():
    with pytest.raises(ValueError, match="Unknown dataset"):
        resolve_dataset_root("not_a_dataset")


def test_tiny_imagenet_missing_paths(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Missing train directory"):
        TinyImageNetTrain(tmp_path)

    root = tmp_path / "tiny"
    root.mkdir()
    with pytest.raises(FileNotFoundError, match="wnids"):
        TinyImageNetVal(root)

    (root / "wnids.txt").write_text("n1\n")
    (root / "val").mkdir()
    with pytest.raises(FileNotFoundError, match="val annotations"):
        TinyImageNetVal(root)


def test_build_dataset_rejects_bad_splits(tmp_path: Path):
    with pytest.raises(ValueError, match="Unsupported dataset"):
        build_dataset("coco", "train", root=str(tmp_path))
    with pytest.raises(ValueError, match="cifar100 split"):
        build_dataset("cifar100", "holdout", root=str(tmp_path))
