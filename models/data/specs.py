"""Shared dataset specification dataclasses."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DatasetSpec:
    """One train/val/eval dataset specification.

    Prefer catalog refs (``dataset_id`` or ``slug`` + ``version``). Legacy
    ``name`` + optional ``root`` remains supported for offline path fallback.
    Call ``materialize_dataset_spec`` before building loaders.
    """

    name: str | None = None
    root: str | None = None
    split: str = "train"
    dataset_id: str | None = None
    slug: str | None = None
    version: str | None = None
