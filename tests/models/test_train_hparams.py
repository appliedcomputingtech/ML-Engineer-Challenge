"""Tests for mixed precision, grad clip, and scheduler config parsing."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import (
    ReduceLROnPlateau,
    SequentialLR,
    StepLR,
)

from models.training.classifier_trainer import build_scheduler, step_scheduler
from models.training.config import load_train_config
from tests.models.conftest import register_catalog_dataset


def _write_minimal_classifier_config(
    path: Path, train_block: dict, dataset_id: str
) -> Path:
    payload = {
        "model": {"architecture": "resnet", "variant": "resnet18"},
        "data": {
            "train_dataset": {"dataset_id": dataset_id, "split": "train"},
            "val_dataset": {"dataset_id": dataset_id, "split": "test"},
            "transforms": {"name": "cifar100_classify", "version": "1"},
        },
        "train": train_block,
    }
    path.write_text(yaml.dump(payload))
    return path


@pytest.fixture
def cifar_dataset_id(catalog_db: Path, tmp_path: Path) -> str:
    return register_catalog_dataset(
        slug="cifar100",
        format="cifar100",
        root=tmp_path / "cifar",
        num_classes=100,
    )


def test_sample_configs_parse_amp_clip_scheduler(seeded_catalog: dict[str, str]):
    config = load_train_config("configs/train/resnet50_cifar100.yml")
    assert config.train.mixed_precision.enabled is True
    assert config.train.mixed_precision.dtype == "float16"
    assert config.train.grad_clip.enabled is True
    assert config.train.grad_clip.max_norm == 1.0
    assert config.train.scheduler.name == "cosine"
    assert config.train.scheduler.warmup_epochs == 2
    assert config.train.amp is True  # alias


def test_legacy_amp_and_grad_clip_scalars(tmp_path: Path, cifar_dataset_id: str):
    path = _write_minimal_classifier_config(
        tmp_path / "legacy.yml",
        {
            "epochs": 5,
            "amp": False,
            "grad_clip": 0.5,
            "scheduler": {"name": "step", "step_size": 2, "gamma": 0.5},
        },
        cifar_dataset_id,
    )
    config = load_train_config(path)
    assert config.train.mixed_precision.enabled is False
    assert config.train.grad_clip.enabled is True
    assert config.train.grad_clip.max_norm == 0.5
    assert config.train.scheduler.name == "step"


def test_grad_clip_null_disables(tmp_path: Path, cifar_dataset_id: str):
    path = _write_minimal_classifier_config(
        tmp_path / "noclip.yml",
        {"epochs": 5, "grad_clip": None, "scheduler": {"name": "none"}},
        cifar_dataset_id,
    )
    config = load_train_config(path)
    assert config.train.grad_clip.enabled is False


def test_mixed_precision_bfloat16(tmp_path: Path, cifar_dataset_id: str):
    path = _write_minimal_classifier_config(
        tmp_path / "bf16.yml",
        {
            "epochs": 5,
            "mixed_precision": {"enabled": True, "dtype": "bfloat16"},
            "scheduler": {"name": "none"},
        },
        cifar_dataset_id,
    )
    config = load_train_config(path)
    assert config.train.mixed_precision.dtype == "bfloat16"


def test_build_cosine_with_warmup_scheduler(tmp_path: Path, cifar_dataset_id: str):
    path = _write_minimal_classifier_config(
        tmp_path / "warm.yml",
        {
            "epochs": 10,
            "scheduler": {"name": "cosine", "warmup_epochs": 2, "eta_min": 1e-5},
        },
        cifar_dataset_id,
    )
    config = load_train_config(path)
    model = nn.Linear(4, 2)
    opt = AdamW(model.parameters(), lr=1e-3)
    sched = build_scheduler(opt, config)
    assert isinstance(sched, SequentialLR)


def test_build_plateau_and_step(tmp_path: Path, cifar_dataset_id: str):
    plateau_path = _write_minimal_classifier_config(
        tmp_path / "plateau.yml",
        {
            "epochs": 10,
            "scheduler": {
                "name": "plateau",
                "monitor": "val_loss",
                "patience": 2,
                "factor": 0.5,
            },
        },
        cifar_dataset_id,
    )
    step_path = _write_minimal_classifier_config(
        tmp_path / "step.yml",
        {"epochs": 10, "scheduler": {"name": "step", "step_size": 3, "gamma": 0.1}},
        cifar_dataset_id,
    )
    model = nn.Linear(4, 2)
    opt = AdamW(model.parameters(), lr=1e-3)

    plateau_cfg = load_train_config(plateau_path)
    plateau = build_scheduler(opt, plateau_cfg)
    assert isinstance(plateau, ReduceLROnPlateau)
    step_scheduler(plateau, {"val_loss": 1.0}, plateau_cfg)

    step_cfg = load_train_config(step_path)
    step = build_scheduler(AdamW(model.parameters(), lr=1e-3), step_cfg)
    assert isinstance(step, StepLR)


def test_invalid_scheduler_rejected(tmp_path: Path, cifar_dataset_id: str):
    path = _write_minimal_classifier_config(
        tmp_path / "bad.yml",
        {"epochs": 5, "scheduler": {"name": "one_cycle"}},
        cifar_dataset_id,
    )
    with pytest.raises(ValueError, match="Unsupported scheduler"):
        load_train_config(path)


def test_warmup_epochs_must_be_less_than_epochs(
    tmp_path: Path, cifar_dataset_id: str
):
    path = _write_minimal_classifier_config(
        tmp_path / "bad_warm.yml",
        {"epochs": 3, "scheduler": {"name": "cosine", "warmup_epochs": 3}},
        cifar_dataset_id,
    )
    with pytest.raises(ValueError, match="warmup_epochs"):
        load_train_config(path)
