"""Train/val DataLoader construction from config."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from models.data.datasets import build_dataset, infer_num_classes
from models.data.transforms import TransformPair, load_transform_recipe


@dataclass
class DataLoaders:
    """Train/val loaders plus inferred metadata."""

    train: DataLoader
    val: DataLoader
    num_classes: int
    class_names: list[str] | None = None
    transforms: TransformPair | None = None


def build_dataloaders(
    train_spec: dict[str, Any],
    val_spec: dict[str, Any],
    batch_size: int = 64,
    num_workers: int = 4,
    image_size: int = 224,
    transforms_recipe: str | Path | None = None,
) -> DataLoaders:
    """Create train and val DataLoaders from config dataset specs.

    Each dataset spec supports::

        name: cifar100 | tiny_imagenet | image_folder
        root: optional path override
        split: train | val | test

    Transforms come from an Albumentations recipe YAML referenced by
    ``transforms_recipe`` (path or short name under ``configs/transforms/``).

    Args:
        train_spec: Train dataset config mapping.
        val_spec: Val dataset config mapping.
        batch_size: Loader batch size.
        num_workers: DataLoader workers.
        image_size: Resize/crop size forwarded to the recipe as ``$IMAGE_SIZE``.
        transforms_recipe: Recipe name/path. Defaults to ``imagenet_classify``.

    Returns:
        ``DataLoaders`` with train/val loaders and class count.
    """
    train_name = str(train_spec["name"])
    val_name = str(val_spec["name"])

    recipe = transforms_recipe or "imagenet_classify"
    transform_pair = load_transform_recipe(recipe, image_size=image_size)

    train_ds = build_dataset(
        name=train_name,
        split=str(train_spec.get("split", "train")),
        root=train_spec.get("root"),
        transform=transform_pair.train,
    )
    val_ds = build_dataset(
        name=val_name,
        split=str(val_spec.get("split", "val")),
        root=val_spec.get("root"),
        transform=transform_pair.val,
    )

    num_classes = infer_num_classes(train_ds)
    class_names = list(getattr(train_ds, "classes", [])) or None

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return DataLoaders(
        train=train_loader,
        val=val_loader,
        num_classes=num_classes,
        class_names=class_names,
        transforms=transform_pair,
    )
