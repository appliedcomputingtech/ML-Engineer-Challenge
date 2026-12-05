"""Albumentations transform recipes loaded from YAML."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import albumentations as A
import numpy as np
import yaml
from albumentations.pytorch import ToTensorV2
from PIL import Image

DEFAULT_TRANSFORMS_DIR = Path("configs/transforms")

# Built-ins that are not attributes of the top-level ``albumentations`` module.
_TRANSFORM_REGISTRY: dict[str, type] = {
    "ToTensorV2": ToTensorV2,
}


@dataclass
class TransformPair:
    """Train and val callable transforms for PyTorch datasets."""

    train: "AlbumentationsTransform"
    val: "AlbumentationsTransform"
    recipe_path: Path
    image_size: int


class AlbumentationsTransform:
    """Adapt an Albumentations pipeline to torchvision-style ``__call__(image)``."""

    def __init__(self, pipeline: A.Compose):
        """Wrap a Compose pipeline.

        Args:
            pipeline: Albumentations compose ending in ``ToTensorV2``.
        """
        self.pipeline = pipeline

    def __call__(self, image: Image.Image | np.ndarray):
        """Apply transforms to a PIL image or HWC uint8 array.

        Args:
            image: Input image.

        Returns:
            CHW float tensor (after ``ToTensorV2``).
        """
        if isinstance(image, Image.Image):
            image = np.asarray(image.convert("RGB"))
        elif isinstance(image, np.ndarray) and image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        return self.pipeline(image=image)["image"]


def resolve_recipe_path(recipe: str | Path) -> Path:
    """Resolve a recipe name or path to an existing YAML file.

    Args:
        recipe: Absolute/relative path, or a short name like ``imagenet_classify``
            that maps to ``configs/transforms/<name>.yml``.

    Returns:
        Path to the recipe YAML.
    """
    path = Path(recipe)
    if path.exists():
        return path.resolve()

    for candidate in (
        DEFAULT_TRANSFORMS_DIR / f"{recipe}.yml",
        DEFAULT_TRANSFORMS_DIR / f"{recipe}.yaml",
        Path(f"{recipe}.yml"),
        Path(f"{recipe}.yaml"),
    ):
        if candidate.exists():
            return candidate.resolve()

    raise FileNotFoundError(
        f"Transform recipe not found: {recipe!r}. "
        f"Expected a path or a file under {DEFAULT_TRANSFORMS_DIR}/"
    )


def _substitute_image_size(node: Any, image_size: int) -> Any:
    """Replace ``$IMAGE_SIZE`` placeholders with the integer image size."""
    if isinstance(node, dict):
        return {k: _substitute_image_size(v, image_size) for k, v in node.items()}
    if isinstance(node, list):
        return [_substitute_image_size(v, image_size) for v in node]
    if isinstance(node, str) and node == "$IMAGE_SIZE":
        return image_size
    return node


def _build_one_transform(name: str, params: dict[str, Any] | None) -> A.BasicTransform:
    params = params or {}
    cls = _TRANSFORM_REGISTRY.get(name) or getattr(A, name, None)
    if cls is None:
        raise ValueError(
            f"Unknown albumentations transform '{name}'. "
            "Use a class name from albumentations or ToTensorV2."
        )
    return cls(**params)


def build_compose_from_steps(steps: list[Any]) -> A.Compose:
    """Build an Albumentations Compose from a YAML step list.

    Each step is a one-key mapping::

        - HorizontalFlip: {p: 0.5}
        - ToTensorV2: {}
    """
    if not isinstance(steps, list):
        raise ValueError("Recipe train/val must be a list of transform steps")

    transforms: list[A.BasicTransform] = []
    for step in steps:
        if not isinstance(step, dict) or len(step) != 1:
            raise ValueError(
                f"Each transform step must be a single-key mapping, got: {step!r}"
            )
        name, params = next(iter(step.items()))
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise ValueError(f"Transform '{name}' params must be a mapping")
        transforms.append(_build_one_transform(str(name), params))
    return A.Compose(transforms)


def load_transform_recipe(
    recipe: str | Path,
    image_size: int | None = None,
) -> TransformPair:
    """Load train/val Albumentations pipelines from a recipe YAML.

    Args:
        recipe: Recipe path or short name under ``configs/transforms/``.
        image_size: Optional override for ``$IMAGE_SIZE`` (and recipe default).

    Returns:
        ``TransformPair`` with torchvision-compatible callables.
    """
    recipe_path = resolve_recipe_path(recipe)
    with recipe_path.open() as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Transform recipe must be a mapping: {recipe_path}")

    resolved_size = int(image_size if image_size is not None else raw.get("image_size", 224))
    raw = _substitute_image_size(raw, resolved_size)

    if "train" not in raw or "val" not in raw:
        raise ValueError(f"Recipe {recipe_path} must define 'train' and 'val' lists")

    train_pipeline = build_compose_from_steps(raw["train"])
    val_pipeline = build_compose_from_steps(raw["val"])
    return TransformPair(
        train=AlbumentationsTransform(train_pipeline),
        val=AlbumentationsTransform(val_pipeline),
        recipe_path=recipe_path,
        image_size=resolved_size,
    )
