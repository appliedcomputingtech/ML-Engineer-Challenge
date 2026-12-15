"""Albumentations transform recipes loaded from YAML."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import albumentations as A
import numpy as np
import yaml
from albumentations.pytorch import ToTensorV2
from PIL import Image

DEFAULT_TRANSFORMS_DIR = Path("configs/transforms")
ENV_TRANSFORMS_DIRS = "TRANSFORMS_DIRS"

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


def transforms_search_dirs() -> list[Path]:
    """Return recipe search directories, including ``TRANSFORMS_DIRS`` extras."""
    dirs = [DEFAULT_TRANSFORMS_DIR]
    extra = os.environ.get(ENV_TRANSFORMS_DIRS, "")
    for part in extra.split(os.pathsep):
        value = part.strip()
        if value:
            dirs.append(Path(value))
    return dirs


def _recipe_identity(path: Path) -> tuple[str, str]:
    """Return ``(name, version)`` from a recipe YAML.

    Args:
        path: Recipe file to inspect.

    Returns:
        Declared recipe name and version.

    Raises:
        ValueError: The file cannot be read, is not a mapping, or omits
            ``name`` / ``version``.
    """
    try:
        raw = yaml.safe_load(path.read_text())
    except OSError as exc:
        raise ValueError(f"Cannot read transform recipe {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in transform recipe {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Transform recipe must be a mapping: {path}")
    name = str(raw.get("name") or "").strip()
    version = str(raw.get("version") or "").strip()
    if not name or not version:
        raise ValueError(f"Transform recipe {path} must declare name and version")
    return name, version


def list_transform_recipes() -> dict[tuple[str, str], Path]:
    """Index released recipes by ``(name, version)``.

    Returns:
        Mapping of recipe identity to the YAML path.

    Raises:
        ValueError: A recipe file is incomplete, or two files declare the
            same name and version.
    """
    index: dict[tuple[str, str], Path] = {}
    for directory in transforms_search_dirs():
        if not directory.is_dir():
            continue
        paths = sorted(directory.glob("*.yml")) + sorted(directory.glob("*.yaml"))
        for path in paths:
            identity = _recipe_identity(path)
            resolved = path.resolve()
            existing = index.get(identity)
            if existing is not None and existing != resolved:
                raise ValueError(
                    f"Duplicate transform recipe {identity[0]}@{identity[1]}: "
                    f"{existing} and {resolved}"
                )
            index[identity] = resolved
    return index


def format_valid_recipes() -> str:
    """Return a comma-separated list of ``name@version`` recipe ids."""
    pairs = sorted(list_transform_recipes())
    if not pairs:
        return "(none)"
    return ", ".join(f"{name}@{version}" for name, version in pairs)


def resolve_recipe_version(name: str, version: str) -> Path:
    """Resolve a released recipe by name and version.

    Args:
        name: Recipe name, for example ``cifar100_classify``.
        version: Recipe version, for example ``1``.

    Returns:
        Path to the matching YAML file.

    Raises:
        ValueError: The pair is not in the released recipe list.
    """
    key = (str(name).strip(), str(version).strip())
    index = list_transform_recipes()
    path = index.get(key)
    if path is None:
        raise ValueError(
            f"Unknown transform recipe {key[0]}@{key[1]}. "
            f"Valid recipes: {format_valid_recipes()}"
        )
    return path


def parse_recipe_pin(raw: Any, *, field: str) -> tuple[str, str, Path]:
    """Require a ``{name, version}`` mapping and resolve the released recipe.

    Args:
        raw: Config value expected to be a mapping with ``name`` and ``version``.
        field: Dotted config path used in error messages.

    Returns:
        ``(name, version, recipe_path)`` for the released recipe.

    Raises:
        ValueError: The pin is missing, malformed, unknown, or has extra keys.
    """
    if not isinstance(raw, dict):
        raise ValueError(f"{field} must be a mapping with name and version")
    extra = sorted(set(raw) - {"name", "version"})
    if extra:
        extra_txt = ", ".join(extra)
        raise ValueError(
            f"Unknown config key(s) under {field}: {extra_txt}. Allowed: name, version"
        )
    name = str(raw.get("name") or "").strip()
    version = str(raw.get("version") or "").strip()
    if not name or not version:
        raise ValueError(f"{field} requires name and version")
    return name, version, resolve_recipe_version(name, version)


def resolve_config_recipe_pin(
    data: dict[str, Any], *, field: str
) -> tuple[str, str, str]:
    """Resolve a required ``transforms`` pin from a config mapping.

    Args:
        data: Mapping that should contain ``transforms: {name, version}``.
        field: Parent config path, for example ``eval`` or ``calibration``.

    Returns:
        ``(name, version, recipe_path)`` with ``recipe_path`` as a string.

    Raises:
        ValueError: The legacy ``transforms_recipe`` key is present, or the
            pin is missing / unknown.
    """
    if "transforms_recipe" in data:
        raise ValueError(
            f"{field}.transforms_recipe is no longer supported; "
            f"pin {field}.transforms.name and {field}.transforms.version"
        )
    name, version, path = parse_recipe_pin(
        data.get("transforms"), field=f"{field}.transforms"
    )
    return name, version, str(path)


def resolve_recipe_path(recipe: str | Path) -> Path:
    """Resolve a recipe name or path to an existing YAML file.

    Short names resolve to the unique released recipe with that name when
    exactly one version exists. Prefer ``resolve_recipe_version`` for train.

    Args:
        recipe: Absolute/relative path, or a short name like ``imagenet_classify``
            that maps to ``configs/transforms/<name>.yml``.

    Returns:
        Path to the recipe YAML.
    """
    path = Path(recipe)
    if path.exists():
        return path.resolve()

    name = str(recipe).strip()
    matches = [
        recipe_path
        for (recipe_name, _version), recipe_path in list_transform_recipes().items()
        if recipe_name == name
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            f"Transform recipe {name!r} has multiple versions. "
            f"Pass name and version. Valid recipes: {format_valid_recipes()}"
        )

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
        f"Valid recipes: {format_valid_recipes()}"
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
