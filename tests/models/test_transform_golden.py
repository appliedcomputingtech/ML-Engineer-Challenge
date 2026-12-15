"""Golden locks for released transform recipes.

A released recipe cannot change train/val steps or val behavior without a
version bump. These tests compare canonical step hashes and the val tensor
against stored hashes. Editing steps while keeping ``version: "1"`` fails here.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from models.data.transforms import (
    _substitute_image_size,
    load_transform_recipe,
    resolve_recipe_version,
)
from tests.models.conftest import publish_transform_recipe

# Val pipelines are deterministic. Hashes are SHA-256 of the CHW float32 bytes
# after applying the shipped recipe at image_size=224.
GOLDEN_VAL_HASHES = {
    ("cifar100_classify", "1"): (
        "4db718252ba79a29638d149cecacb8f73144d24beffc0abde764d83ad576bf9b"
    ),
    ("imagenet_classify", "1"): (
        "c1d5ea8db15d17a957ed2088b42db9999ad91f0e52c9ae3584456f815dac3554"
    ),
}

# Canonical train+val step lists after ``$IMAGE_SIZE`` substitution at 224.
GOLDEN_STEP_HASHES = {
    ("cifar100_classify", "1"): (
        "c1e3c12cf19d20aa694d800f8ebedffc7aa9909afcd87b8a46459d34fb1a237c"
    ),
    ("imagenet_classify", "1"): (
        "517f083564275c062d51ebf7844ed46d692f059e38682724c64bee528527cc4f"
    ),
}


def _fixed_image() -> Image.Image:
    """Return a deterministic 32x32 RGB image."""
    pixels = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
    return Image.fromarray(pixels, mode="RGB")


def _tensor_hash(tensor) -> str:
    """Hash a CHW tensor's contiguous float32 bytes."""
    array = tensor.detach().cpu().contiguous().numpy().astype(np.float32, copy=False)
    return hashlib.sha256(array.tobytes()).hexdigest()


def _recipe_step_hash(path: Path, *, image_size: int = 224) -> str:
    """Hash canonical train/val steps from a recipe YAML."""
    raw = yaml.safe_load(path.read_text())
    resolved = _substitute_image_size(raw, image_size)
    payload = {"train": resolved["train"], "val": resolved["val"]}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


@pytest.mark.parametrize(
    ("name", "version"),
    [("cifar100_classify", "1"), ("imagenet_classify", "1")],
)
def test_released_recipe_val_tensor_matches_golden(name: str, version: str):
    path = resolve_recipe_version(name, version)
    pair = load_transform_recipe(path, image_size=224)
    tensor = pair.val(_fixed_image())
    assert tuple(tensor.shape) == (3, 224, 224)
    assert _tensor_hash(tensor) == GOLDEN_VAL_HASHES[(name, version)]
    assert _recipe_step_hash(path) == GOLDEN_STEP_HASHES[(name, version)]


def test_changed_steps_without_version_bump_miss_golden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source = resolve_recipe_version("cifar100_classify", "1")
    raw = yaml.safe_load(source.read_text())
    raw["train"][3] = {"HorizontalFlip": {"p": 0.1}}
    raw["val"][-2] = {
        "Normalize": {
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
        }
    }
    publish_transform_recipe(tmp_path, monkeypatch, raw, filename="cifar_mutated.yml")
    with pytest.raises(ValueError, match="Duplicate transform recipe"):
        resolve_recipe_version("cifar100_classify", "1")

    mutated_path = tmp_path / "transforms" / "cifar_mutated.yml"
    pair = load_transform_recipe(source, image_size=224)
    mutated = load_transform_recipe(mutated_path, image_size=224)
    assert _tensor_hash(pair.val(_fixed_image())) == GOLDEN_VAL_HASHES[
        ("cifar100_classify", "1")
    ]
    assert _tensor_hash(mutated.val(_fixed_image())) != GOLDEN_VAL_HASHES[
        ("cifar100_classify", "1")
    ]
    assert _recipe_step_hash(source) == GOLDEN_STEP_HASHES[("cifar100_classify", "1")]
    assert _recipe_step_hash(mutated_path) != GOLDEN_STEP_HASHES[
        ("cifar100_classify", "1")
    ]


def test_train_step_edit_misses_golden_step_hash(tmp_path: Path):
    source = resolve_recipe_version("cifar100_classify", "1")
    raw = yaml.safe_load(source.read_text())
    raw["train"][3] = {"HorizontalFlip": {"p": 0.1}}
    mutated = tmp_path / "cifar_train_mutated.yml"
    mutated.write_text(yaml.safe_dump(raw, sort_keys=False))
    assert _recipe_step_hash(source) == GOLDEN_STEP_HASHES[("cifar100_classify", "1")]
    assert _recipe_step_hash(mutated) != GOLDEN_STEP_HASHES[("cifar100_classify", "1")]
