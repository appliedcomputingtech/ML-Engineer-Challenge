"""Resolve dataset specs from the Postgres catalog or local path fallback."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from models.data.datasets import resolve_dataset_root
from models.data.specs import DatasetSpec
from models.db.repositories.datasets import (
    DatasetNotFoundError,
    get_dataset_by_id,
    verify_dataset_row,
)
from models.db.session import get_session
from models.db.settings import load_database_settings

_SUPPORTED_FORMATS = frozenset({"cifar100", "tiny_imagenet", "image_folder", "yolo"})


@dataclass(frozen=True)
class ResolvedDataset:
    """Concrete dataset location after catalog or path resolution."""

    name: str
    root: str
    split: str
    dataset_id: str | None = None
    slug: str | None = None
    version: str | None = None
    num_classes: int | None = None


def parse_dataset_mapping(raw: Any, default_split: str) -> DatasetSpec:
    """Parse a YAML dataset mapping into a ``DatasetSpec``.

    Accepts catalog references (``dataset_id`` and/or ``slug`` + ``version``)
    and/or legacy ``name`` + optional ``root``.

    Args:
        raw: Mapping from YAML.
        default_split: Split used when ``split`` is omitted.

    Returns:
        Unresolved ``DatasetSpec`` (call ``materialize_dataset_spec`` next).

    Raises:
        ValueError: Missing required keys or wrong type.
    """
    if not isinstance(raw, dict):
        raise ValueError("dataset spec must be a mapping")

    name_raw = raw.get("name")
    dataset_id = raw.get("dataset_id")
    slug = raw.get("slug")
    version = raw.get("version")
    root = raw.get("root")
    split = str(raw.get("split", default_split))

    name = str(name_raw).strip() if name_raw not in (None, "") else None
    dataset_id_s = str(dataset_id).strip() if dataset_id not in (None, "") else None
    slug_s = str(slug).strip() if slug not in (None, "") else None
    version_s = (
        str(version).strip()
        if version not in (None, "")
        else ("1" if slug_s or dataset_id_s else None)
    )

    if not name and not dataset_id_s and not slug_s:
        raise ValueError(
            "Dataset spec requires 'name', 'dataset_id', or 'slug' "
            "(catalog slug + optional version)"
        )

    return DatasetSpec(
        name=name,
        root=str(root) if root is not None else None,
        split=split,
        dataset_id=dataset_id_s,
        slug=slug_s,
        version=version_s,
    )


def _lookup_catalog_row(*, dataset_id: str | None, slug: str | None, version: str):
    settings = load_database_settings()
    if not settings.enabled:
        raise RuntimeError(
            "Dataset catalog reference set but database.enabled is false. "
            "Enable the database or use name/root path fallback."
        )
    with get_session(settings) as session:
        if dataset_id:
            try:
                uid = uuid.UUID(str(dataset_id))
            except ValueError as exc:
                raise ValueError(f"Invalid dataset_id UUID: {dataset_id!r}") from exc
            try:
                from models.db.repositories.datasets import get_dataset_by_id

                row = get_dataset_by_id(session, uid)
            except DatasetNotFoundError as exc:
                raise FileNotFoundError(str(exc)) from exc
            session.expunge(row)
            return row
        assert slug is not None
        try:
            from models.db.repositories.datasets import get_dataset_by_slug_version

            row = get_dataset_by_slug_version(session, slug, version)
        except DatasetNotFoundError as exc:
            raise FileNotFoundError(str(exc)) from exc
        session.expunge(row)
        return row


def resolve_dataset_spec(
    spec: DatasetSpec,
    *,
    require_exists: bool = True,
) -> ResolvedDataset:
    """Resolve a ``DatasetSpec`` via catalog id/slug or local path fallback.

    Catalog fields win when present: ``dataset_id`` or ``slug`` (+ ``version``).
    Otherwise uses ``name`` + optional ``root`` via ``resolve_dataset_root``.

    Args:
        spec: Dataset specification from YAML.
        require_exists: When True, require the resolved root to exist on disk.

    Returns:
        ``ResolvedDataset`` with absolute ``root``.

    Raises:
        ValueError: Invalid / incomplete spec.
        FileNotFoundError: Catalog row or disk root missing.
        DatasetHashMismatchError: Catalog bytes no longer match ``content_hash``.
        RuntimeError: Catalog ref used while database is disabled.
    """
    split = (spec.split or "train").strip() or "train"

    if spec.dataset_id or spec.slug:
        version = (spec.version or "1").strip() or "1"
        row = _lookup_catalog_row(
            dataset_id=spec.dataset_id,
            slug=spec.slug,
            version=version,
        )
        fmt = str(row.format).strip().lower()
        if fmt not in _SUPPORTED_FORMATS:
            raise ValueError(
                f"Catalog dataset {row.slug!r} has unsupported format {fmt!r}"
            )
        root_path = Path(row.root_uri)
        if require_exists and not root_path.exists():
            raise FileNotFoundError(
                f"Catalog dataset root not found on disk: {row.root_uri} "
                f"(slug={row.slug!r} version={row.version!r})."
            )
        if root_path.exists():
            with get_session() as session:
                attached = get_dataset_by_id(session, row.id)
                row = verify_dataset_row(session, attached)
                session.expunge(row)
        # Explicit YAML root overrides catalog pointer when both are set.
        if spec.root:
            root_path = resolve_dataset_root(fmt, spec.root)
        name = (spec.name or fmt).strip().lower()
        if name != fmt and spec.name:
            # Allow name to confirm format; mismatch is an error.
            if name not in _SUPPORTED_FORMATS:
                raise ValueError(f"Unsupported dataset name {spec.name!r}")
            if name != fmt:
                raise ValueError(
                    f"Dataset name {spec.name!r} does not match catalog "
                    f"format {fmt!r} for slug={row.slug!r}"
                )
        return ResolvedDataset(
            name=fmt,
            root=str(root_path.resolve() if root_path.exists() else root_path),
            split=split,
            dataset_id=str(row.id),
            slug=row.slug,
            version=row.version,
            num_classes=row.num_classes,
        )

    if not spec.name:
        raise ValueError("Dataset spec requires 'name' when not using catalog refs")
    name = spec.name.strip().lower()
    if name not in _SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported dataset '{spec.name}'. "
            f"Use one of {sorted(_SUPPORTED_FORMATS)}."
        )
    if require_exists:
        root = resolve_dataset_root(name, spec.root)
    else:
        from models.data.datasets import DEFAULT_DATASET_ROOTS

        if spec.root:
            root = Path(spec.root).expanduser()
            if not root.is_absolute():
                root = Path.cwd() / root
            root = root.resolve()
        elif name in DEFAULT_DATASET_ROOTS:
            root = Path(DEFAULT_DATASET_ROOTS[name]).resolve()
        else:
            raise ValueError(f"Unknown dataset '{name}' and no root provided")
    return ResolvedDataset(
        name=name,
        root=str(root),
        split=split,
        dataset_id=None,
        slug=spec.slug,
        version=spec.version,
        num_classes=None,
    )


def materialize_dataset_spec(
    spec: DatasetSpec,
    *,
    require_exists: bool = True,
) -> DatasetSpec:
    """Return a ``DatasetSpec`` with ``name``/``root`` filled from resolve.

    Args:
        spec: Possibly catalog-referenced spec.
        require_exists: Forwarded to ``resolve_dataset_spec``.

    Returns:
        Spec safe to pass to ``build_dataset`` / trainers.
    """
    resolved = resolve_dataset_spec(spec, require_exists=require_exists)
    return DatasetSpec(
        name=resolved.name,
        root=resolved.root,
        split=resolved.split,
        dataset_id=resolved.dataset_id,
        slug=resolved.slug,
        version=resolved.version,
    )
