"""Unit + smoke tests for performance regression."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from PIL import Image

from models.architectures.efficientnet import EfficientNetModel
from models.mlflow_tracking.client import (
    configure_mlflow,
    log_artifact,
    log_metrics,
    start_run,
)
from models.mlflow_tracking.lineage import (
    CHECKPOINT_ARTIFACT_PATH,
    STAGE_OPTIMIZE,
    STAGE_REGRESSION,
    STAGE_VALIDATE,
)
from models.db.catalog_models import attach_mlflow_mirror, register_trained_model
from models.db.session import get_session
from models.db.repositories.models import set_alias as catalog_set_alias
from models.mlflow_tracking.registry import register_checkpoint
from models.mlflow_tracking.search import search_runs_by_stage
from models.regression import main as regression_main
from models.validation.regression import (
    RegressionBudgets,
    evaluate_regression,
)
from models.validation.regression_config import load_regression_config
from models.validation.regression_pipeline import run_regression


def test_evaluate_regression_pass_and_fail():
    baseline = {
        "top1": 0.80,
        "macro_f1": 0.70,
        "ece": 0.10,
        "latency_ms_cpu": 10.0,
        "size_mb": 20.0,
    }
    ok_cand = {
        "top1": 0.79,
        "macro_f1": 0.69,
        "ece": 0.11,
        "latency_ms_cpu": 11.0,
        "size_mb": 21.0,
    }
    budgets = RegressionBudgets(
        max_top1_drop=0.02,
        max_macro_f1_drop=0.05,
        max_ece_increase=0.05,
        max_latency_ratio=1.25,
        max_size_mb_increase=5.0,
    )
    ok = evaluate_regression(baseline, ok_cand, budgets)
    assert ok.regression_passed is True

    bad_cand = {
        "top1": 0.70,
        "macro_f1": 0.50,
        "ece": 0.30,
        "latency_ms_cpu": 20.0,
        "size_mb": 40.0,
    }
    bad = evaluate_regression(baseline, bad_cand, budgets)
    assert bad.regression_passed is False
    assert any(c.failed for c in bad.checks)


def test_evaluate_regression_skips_unset_budgets():
    result = evaluate_regression(
        {"top1": 0.9},
        {"top1": 0.5},
        RegressionBudgets(),
    )
    assert result.regression_passed is True
    assert result.checks == []


def test_evaluate_regression_missing_metric_fails_set_budget():
    result = evaluate_regression(
        {"top1": 0.9},
        {},
        RegressionBudgets(max_top1_drop=0.01),
    )
    assert result.regression_passed is False
    assert result.checks[0].failed is True


def _write_image_folder(root: Path, *, n_per_class: int = 4) -> Path:
    for cls_i, cls in enumerate(("class0", "class1")):
        d = root / cls
        d.mkdir(parents=True)
        for i in range(n_per_class):
            color = (30 + cls_i * 80, 40, 50 + i * 10)
            Image.new("RGB", (64, 64), color=color).save(d / f"{i}.png")
    return root


@pytest.fixture
def regression_setup(tmp_path: Path, mlflow_env: Path, catalog_db: Path):
    """Register baseline + candidate; seed validate/optimize metrics."""
    configure_mlflow()
    data_root = _write_image_folder(tmp_path / "images")
    from tests.models.conftest import register_folder_dataset

    dataset_id = register_folder_dataset(data_root, "reg_folder")

    def _register(name: str, seed: int) -> tuple[str, Path]:
        model = EfficientNetModel(
            variant="efficientnet_b0",
            num_classes=2,
            pretrained=False,
            device="cpu",
        )
        ckpt = tmp_path / f"{name}.pt"
        model.save(str(ckpt))
        with start_run(run_name=f"{name}_train", tags={"stage": "train"}) as run:
            log_artifact(ckpt, artifact_path=CHECKPOINT_ARTIFACT_PATH)
            run_id = run.info.run_id
        registered = register_checkpoint(name="reg_demo", run_id=run_id)
        return registered.model_uri, ckpt

    baseline_uri, ckpt_base = _register("base", 0)
    candidate_uri, ckpt_cand = _register("cand", 1)
    row_base = register_trained_model(
        name="reg_demo",
        model_type="classification",
        artifact_uri=str(ckpt_base),
        architecture="efficientnet",
        variant="efficientnet_b0",
    )
    row_cand = register_trained_model(
        name="reg_demo",
        model_type="classification",
        artifact_uri=str(ckpt_cand),
        architecture="efficientnet",
        variant="efficientnet_b0",
    )
    assert row_base and row_cand
    attach_mlflow_mirror(
        row_base.id, mlflow_model_uri=baseline_uri, registry_version="1"
    )
    attach_mlflow_mirror(
        row_cand.id, mlflow_model_uri=candidate_uri, registry_version="2"
    )
    with get_session() as session:
        catalog_set_alias(session, row_base.id, "production_ready")
        catalog_set_alias(session, row_cand.id, "challenger")

    with start_run(
        run_name="base_validate",
        tags={
            "stage": STAGE_VALIDATE,
            "candidate_model_uri": baseline_uri,
        },
        params={"model_uri": baseline_uri},
    ):
        log_metrics(
            {
                "validation_passed": 1,
                "top1": 0.90,
                "macro_f1": 0.85,
                "ece": 0.05,
            }
        )

    with start_run(
        run_name="base_opt",
        tags={"stage": STAGE_OPTIMIZE, "candidate_model_uri": baseline_uri},
        params={"mlflow_model_uri": baseline_uri},
    ):
        log_metrics(
            {
                "size_mb": 20.0,
                "latency_ms_cpu": 10.0,
                "model_onnx__size_mb": 20.0,
                "model_onnx__latency_ms_cpu": 10.0,
            }
        )
    with start_run(
        run_name="cand_opt",
        tags={"stage": STAGE_OPTIMIZE, "candidate_model_uri": candidate_uri},
        params={"mlflow_model_uri": candidate_uri},
    ):
        log_metrics(
            {
                "size_mb": 21.0,
                "latency_ms_cpu": 50.0,
                "model_onnx__size_mb": 21.0,
                "model_onnx__latency_ms_cpu": 50.0,
            }
        )

    def write_cfg(*, max_latency_ratio: float) -> Path:
        path = tmp_path / f"reg_{max_latency_ratio}.yml"
        path.write_text(
            yaml.dump(
                {
                    "experiment": {
                        "name": "reg_demo_regression",
                        "output_dir": str(tmp_path / f"out_{max_latency_ratio}"),
                        "device": "cpu",
                    },
                    "model": {
                        "architecture": "efficientnet",
                        "variant": "efficientnet_b0",
                        "num_classes": 2,
                        "mlflow_model_name": "reg_demo",
                    },
                    "baseline": {"mlflow_model_alias": "production_ready"},
                    "candidate": {"mlflow_model_alias": "challenger"},
                    "eval": {
                        "dataset": {"dataset_id": dataset_id, "split": "val"},
                        "transforms": {
                            "name": "imagenet_classify",
                            "version": "1",
                        },
                        "image_size": 64,
                        "batch_size": 4,
                        "num_workers": 0,
                        "max_batches": 2,
                    },
                    "budgets": {
                        "max_top1_drop": 1.0,
                        "max_macro_f1_drop": 1.0,
                        "max_ece_increase": 1.0,
                        "max_latency_ratio": max_latency_ratio,
                        "max_size_mb_increase": 10.0,
                    },
                }
            )
        )
        return path

    return {
        "write_cfg": write_cfg,
        "baseline_uri": baseline_uri,
        "candidate_uri": candidate_uri,
    }


def test_regression_pipeline_pass(regression_setup, mlflow_env):
    # Candidate latency 50 / baseline 10 = 5.0; budget 6.0 passes.
    cfg = load_regression_config(
        regression_setup["write_cfg"](max_latency_ratio=6.0)
    )
    summary = run_regression(cfg)
    assert summary["regression_passed"] == 1
    assert summary["baseline_model_uri"] == regression_setup["baseline_uri"]
    assert (Path(cfg.experiment.output_dir) / "regression_report.json").exists()
    runs = search_runs_by_stage(STAGE_REGRESSION)
    assert runs
    assert runs[0].metrics.get("regression_passed") == 1.0


def test_regression_pipeline_fail_and_cli(regression_setup, mlflow_env):
    # Candidate latency ratio 5.0 exceeds budget 1.2.
    cfg_path = regression_setup["write_cfg"](max_latency_ratio=1.2)
    summary = run_regression(load_regression_config(cfg_path))
    assert summary["regression_passed"] == 0
    assert any(c["failed"] and c["name"] == "latency_ratio" for c in summary["checks"])
    assert regression_main(["--config", str(cfg_path), "--allow-dirty"]) == 1
