"""Seed default challenge datasets into the catalog."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

from sqlmodel import Session, select

from models.data.datasets import DEFAULT_DATASET_ROOTS
from models.db.repositories.datasets import (
    DatasetAlreadyExistsError,
    DatasetNotFoundError,
    create_dataset,
    get_dataset_by_slug_version,
)
from models.db.tables.datasets import Dataset, DatasetCreate
from models.db.tables.models import ModelRecord
from models.db.tables.predictions import Prediction
from models.db.uris import normalize_uri

# uuid5 namespace for shipped catalog IDs referenced by training YAMLs.
_SEED_ID_NAMESPACE = uuid.NAMESPACE_URL


def seed_dataset_id(slug: str, version: str = "1") -> uuid.UUID:
    """Return the stable catalog id for a seeded ``slug@version`` row."""
    return uuid.uuid5(
        _SEED_ID_NAMESPACE,
        f"appliedcomputing:dataset:{slug}:{version}",
    )


# Shipped training YAMLs pin these IDs. Re-seed a new catalog to recreate them.
CIFAR100_DATASET_ID = seed_dataset_id("cifar100")
TINY_IMAGENET_DATASET_ID = seed_dataset_id("tiny_imagenet")
COCO_SAMPLE_DATASET_ID = seed_dataset_id("coco_sample")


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
    SeedSpec(
        slug="coco_sample",
        display_name="COCO sample (YOLO)",
        format="yolo",
        root_key="coco_sample",
        num_classes=80,
        notes="Seeded COCO sample; Ultralytics data.yaml lives under root_uri",
    ),
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


class SeedIdMismatchError(RuntimeError):
    """Raised when a seeded slug@version row cannot be moved to its uuid5 id."""


def _dataset_is_referenced(session: Session, dataset_id: uuid.UUID) -> bool:
    model_hit = session.exec(
        select(ModelRecord.id).where(ModelRecord.dataset_id == dataset_id)
    ).first()
    if model_hit is not None:
        return True
    pred_hit = session.exec(
        select(Prediction.id).where(Prediction.dataset_id == dataset_id)
    ).first()
    return pred_hit is not None


def _align_seed_id(session: Session, row: Dataset, expected: uuid.UUID) -> Dataset:
    """Rewrite an unreferenced seed row onto the uuid5 id pinned by train YAMLs."""
    if row.id == expected:
        return row
    if _dataset_is_referenced(session, row.id):
        raise SeedIdMismatchError(
            f"Catalog dataset {row.slug}@{row.version} has id={row.id}, "
            f"but shipped train configs pin {expected}. Existing model or "
            "prediction rows reference the old id. Recreate the catalog "
            "(wipe Postgres / SQLite) and re-run make dataset-seed."
        )
    session.delete(row)
    session.commit()
    return create_dataset(
        session,
        DatasetCreate(
            slug=row.slug,
            version=row.version,
            display_name=row.display_name,
            format=row.format,
            root_uri=row.root_uri,
            split_default=row.split_default,
            content_hash=row.content_hash,
            num_classes=row.num_classes,
            notes=row.notes,
            created_by=row.created_by or "seed",
        ),
        dataset_id=expected,
    )


def seed_default_datasets(
    session: Session,
    *,
    require_exists: bool = False,
    base: Path | None = None,
) -> list[Dataset]:
    """Register CIFAR-100, Tiny-ImageNet, and COCO sample rows if missing.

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
            results.append(
                _align_seed_id(
                    session,
                    existing,
                    seed_dataset_id(spec.slug, spec.version),
                )
            )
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
            results.append(
                create_dataset(
                    session,
                    payload,
                    base=root,
                    dataset_id=seed_dataset_id(spec.slug, spec.version),
                )
            )
        except DatasetAlreadyExistsError:
            results.append(
                get_dataset_by_slug_version(session, spec.slug, spec.version)
            )
    return results
