"""Integration tests for validate release gate + production_ready alias."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from PIL import Image

from models.architectures.efficientnet import EfficientNetModel
from models.mlflow_tracking.client import configure_mlflow, log_artifact, start_run
from models.mlflow_tracking.lineage import (
    ALIAS_PRODUCTION_READY,
    CHECKPOINT_ARTIFACT_PATH,
    STAGE_VALIDATE,
)
from models.mlflow_tracking.registry import register_checkpoint
from models.mlflow_tracking.search import search_runs_by_stage
from models.validate import main as validate_main
from models.validation.config import load_validate_config
from models.validation.pipeline import run_validate


def _write_image_folder(root: Path, *, n_per_class: int = 4) -> Path:
    for cls_i, cls in enumerate(("class0", "class1")):
        d = root / cls
        d.mkdir(parents=True)
        for i in range(n_per_class):
            color = (30 + cls_i * 80, 40, 50 + i * 10)
            Image.new("RGB", (64, 64), color=color).save(d / f"{i}.png")
    return root


@pytest.fixture
def tiny_validate_setup(tmp_path: Path, mlflow_env: Path):
    """Register a tiny EfficientNet + image_folder eval set."""
    configure_mlflow()
    data_root = _write_image_folder(tmp_path / "images")
    model = EfficientNetModel(
        variant="efficientnet_b0",
        num_classes=2,
        pretrained=False,
        device="cpu",
    )
    ckpt = tmp_path / "best.pt"
    model.save(str(ckpt))

    with start_run(run_name="val_src", tags={"stage": "train"}) as run:
        log_artifact(ckpt, artifact_path=CHECKPOINT_ARTIFACT_PATH)
        run_id = run.info.run_id
    registered = register_checkpoint(name="val_eff_demo", run_id=run_id)

    def _write_cfg(*, min_top1: float, promote: bool = True) -> Path:
        path = tmp_path / f"validate_{min_top1}.yml"
        path.write_text(
            yaml.dump(
                {
                    "experiment": {
                        "name": "val_eff_demo_validate",
                        "output_dir": str(tmp_path / f"out_{min_top1}"),
                        "device": "cpu",
                    },
                    "model": {
                        "architecture": "efficientnet",
                        "variant": "efficientnet_b0",
                        "num_classes": 2,
                        "mlflow_model_uri": registered.model_uri,
                    },
                    "artifacts": ["pytorch"],
                    "eval": {
                        "dataset": {
                            "name": "image_folder",
                            "root": str(data_root),
                            "split": "val",
                        },
                        "transforms_recipe": "imagenet_classify",
                        "image_size": 64,
                        "batch_size": 4,
                        "num_workers": 0,
                        "max_batches": 2,
                    },
                    "gates": {"min_top1": min_top1},
                    "promote_production_ready": promote,
                }
            )
        )
        return path

    return {
        "model_uri": registered.model_uri,
        "write_cfg": _write_cfg,
        "name": "val_eff_demo",
    }


def test_validate_pass_sets_production_ready(tiny_validate_setup, mlflow_env):
    cfg_path = tiny_validate_setup["write_cfg"](min_top1=0.0)
    config = load_validate_config(cfg_path)
    summary = run_validate(config)
    assert summary["validation_passed"] == 1
    assert summary["production_ready_uri"] == "models:/val_eff_demo/production_ready"
    out = Path(config.experiment.output_dir)
    assert (out / "validation_metrics.json").exists()
    assert (out / "score_histogram.json").exists()
    assert (out / "pca.npz").exists()
    assert (out / "reference_embeddings.npy").exists()
    assert (out / "embedding_psi_bins.json").exists()
    assert (out / "cluster_centers.npy").exists()

    client = MlflowClient()
    mv = client.get_model_version_by_alias("val_eff_demo", ALIAS_PRODUCTION_READY)
    assert str(mv.version) == "1"

    runs = search_runs_by_stage(STAGE_VALIDATE)
    assert runs
    assert runs[0].metrics.get("validation_passed") == 1.0
    assert "top1" in runs[0].metrics


def test_validate_fail_does_not_set_production_ready(tiny_validate_setup, mlflow_env):
    cfg_path = tiny_validate_setup["write_cfg"](min_top1=0.999)
    config = load_validate_config(cfg_path)
    summary = run_validate(config)
    assert summary["validation_passed"] == 0
    assert "production_ready_uri" not in summary
    assert summary["gates"]["failures"]

    client = MlflowClient()
    with pytest.raises(MlflowException):
        client.get_model_version_by_alias("val_eff_demo", ALIAS_PRODUCTION_READY)

    runs = search_runs_by_stage(STAGE_VALIDATE)
    assert runs[0].metrics.get("validation_passed") == 0.0


def test_validate_cli_exit_codes(tiny_validate_setup, mlflow_env):
    pass_cfg = tiny_validate_setup["write_cfg"](min_top1=0.0)
    fail_cfg = tiny_validate_setup["write_cfg"](min_top1=0.999)
    assert validate_main(["--config", str(pass_cfg)]) == 0
    assert validate_main(["--config", str(fail_cfg)]) == 1


def test_validate_promote_disabled_skips_alias(tiny_validate_setup, mlflow_env):
    cfg_path = tiny_validate_setup["write_cfg"](min_top1=0.0, promote=False)
    summary = run_validate(load_validate_config(cfg_path))
    assert summary["validation_passed"] == 1
    assert "production_ready_uri" not in summary
    client = MlflowClient()
    with pytest.raises(MlflowException):
        client.get_model_version_by_alias("val_eff_demo", ALIAS_PRODUCTION_READY)
