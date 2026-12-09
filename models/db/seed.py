"""Seed default challenge datasets into the catalog."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sqlmodel import Session

from models.data.datasets import DEFAULT_DATASET_ROOTS
from models.db.repositories.datasets import (
    DatasetAlreadyExistsError,
    DatasetNotFoundError,
    create_dataset,
    get_dataset_by_slug_version,
)
from models.db.tables.datasets import Dataset, DatasetCreate
from models.db.uris import normalize_uri


@dataclass(frozen=True)
class SeedSpec:
    """Builtin dataset registration defaults."""

    slug: str
    display_name: str
    format: str
    root_key: str
    num_classes: int
    split_default: str = "train"
    version: str = "1"
    notes: str = "Seeded from DEFAULT_DATASET_ROOTS"


DEFAULT_SEEDS: tuple[SeedSpec, ...] = (
    SeedSpec(
        slug="cifar100",
        display_name="CIFAR-100",
        format="cifar100",
        root_key="cifar100",
        num_classes=100,
    ),
    SeedSpec(
        slug="tiny_imagenet",
        display_name="Tiny ImageNet-200",
        format="tiny_imagenet",
        root_key="tiny_imagenet",
        num_classes=200,
    ),
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def seed_default_datasets(
    session: Session,
    *,
    require_exists: bool = False,
    base: Path | None = None,
) -> list[Dataset]:
    """Register CIFAR-100 and Tiny-ImageNet catalog rows if missing.

    Args:
        session: Open SQLModel session.
        require_exists: When True, raise ``FileNotFoundError`` if a root is
            missing on disk. When False, still register the absolute path.
        base: Repo root used to resolve relative ``DEFAULT_DATASET_ROOTS``.

    Returns:
        List of created or already-present ``Dataset`` rows.
    """
    root = base if base is not None else _repo_root()
    results: list[Dataset] = []
    for spec in DEFAULT_SEEDS:
        relative = DEFAULT_DATASET_ROOTS[spec.root_key]
        absolute = normalize_uri(relative, base=root)
        if require_exists and not Path(absolute).exists():
            raise FileNotFoundError(
                f"Dataset root not found for seed {spec.slug!r}: {absolute}. "
                "Run `make download_all_datasets` or set require_exists=False."
            )
        try:
            existing = get_dataset_by_slug_version(session, spec.slug, spec.version)
            results.append(existing)
            continue
        except DatasetNotFoundError:
            pass

        payload = DatasetCreate(
            slug=spec.slug,
            version=spec.version,
            display_name=spec.display_name,
            format=spec.format,
            root_uri=absolute,
            split_default=spec.split_default,
            num_classes=spec.num_classes,
            notes=spec.notes,
            created_by="seed",
        )
        try:
            results.append(create_dataset(session, payload, base=root))
        except DatasetAlreadyExistsError:
            results.append(
                get_dataset_by_slug_version(session, spec.slug, spec.version)
            )
    return results
