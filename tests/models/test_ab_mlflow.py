"""Integration tests for A/B pipeline + optional promote."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from PIL import Image

from models.ab_test import main as ab_main
from models.architectures.efficientnet import EfficientNetModel
from models.mlflow_tracking.client import configure_mlflow, log_artifact, start_run
from models.mlflow_tracking.lineage import (
    ALIAS_CHALLENGER,
    ALIAS_PRODUCTION_READY,
    CHECKPOINT_ARTIFACT_PATH,
    STAGE_AB_TEST,
)
from models.mlflow_tracking.registry import register_checkpoint, set_alias
from models.mlflow_tracking.search import search_runs_by_stage
from models.training.config import DatasetSpec
from models.validation.ab import ABDecision
from models.validation.ab_config import (
    ABExperimentConfig,
    ABModelSide,
    ABTestConfig,
    load_ab_test_config,
)
from models.validation.ab_pipeline import run_ab_test
from models.validation.config import ValidateEvalConfig


def _write_image_folder(root: Path, *, n_per_class: int = 4) -> Path:
    for cls_i, cls in enumerate(("class0", "class1")):
        d = root / cls
        d.mkdir(parents=True)
        for i in range(n_per_class):
            color = (20 + cls_i * 90, 30, 40 + i * 5)
            Image.new("RGB", (64, 64), color=color).save(d / f"{i}.png")
    return root


def _register_ckpt(tmp_path: Path, name: str) -> str:
    model = EfficientNetModel(
        variant="efficientnet_b0",
        num_classes=2,
        pretrained=False,
        device="cpu",
    )
    ckpt = tmp_path / f"{name}.pt"
    model.save(str(ckpt))
    with start_run(run_name=f"train_{name}", tags={"stage": "train"}) as run:
        log_artifact(ckpt, artifact_path=CHECKPOINT_ARTIFACT_PATH)
        run_id = run.info.run_id
    return register_checkpoint(name=name, run_id=run_id).model_uri


@pytest.fixture
def ab_setup(tmp_path: Path, mlflow_env: Path):
    configure_mlflow()
    data_root = _write_image_folder(tmp_path / "images")
    # Two versions under the same registered name.
    uri_v1 = _register_ckpt(tmp_path, "ab_demo")
    model = EfficientNetModel(
        variant="efficientnet_b0",
        num_classes=2,
        pretrained=False,
        device="cpu",
    )
    ckpt2 = tmp_path / "v2.pt"
    model.save(str(ckpt2))
    with start_run(run_name="train_v2", tags={"stage": "train"}) as run:
        log_artifact(ckpt2, artifact_path=CHECKPOINT_ARTIFACT_PATH)
        run_id = run.info.run_id
    uri_v2 = register_checkpoint(name="ab_demo", run_id=run_id).model_uri
    set_alias("ab_demo", ALIAS_PRODUCTION_READY, 1)
    set_alias("ab_demo", ALIAS_CHALLENGER, 2)

    def write_cfg(*, promote: bool = False) -> Path:
        path = tmp_path / f"ab_{promote}.yml"
        path.write_text(
            yaml.dump(
                {
                    "experiment": {
                        "name": "ab_demo_test",
                        "output_dir": str(tmp_path / f"out_{promote}"),
                        "device": "cpu",
                    },
                    "model": {
                        "architecture": "efficientnet",
                        "variant": "efficientnet_b0",
                        "num_classes": 2,
                    },
                    "baseline": {"mlflow_model_uri": uri_v1},
                    "candidate": {"mlflow_model_uri": uri_v2},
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
                    "gates": {"min_top1": 0.0},
                    "alpha": 0.05,
                    "bootstrap_resamples": 20,
                    "promote": promote,
                }
            )
        )
        return path

    return {
        "write_cfg": write_cfg,
        "uri_v1": uri_v1,
        "uri_v2": uri_v2,
    }


def test_load_ab_config_shared_name(tmp_path: Path):
    data_root = _write_image_folder(tmp_path / "images")
    path = tmp_path / "ab.yml"
    path.write_text(
        yaml.dump(
            {
                "experiment": {"name": "x", "output_dir": str(tmp_path / "o")},
                "model": {
                    "architecture": "efficientnet",
                    "variant": "efficientnet_b0",
                    "num_classes": 2,
                    "mlflow_model_name": "shared",
                },
                "baseline": {},
                "candidate": {},
                "eval": {
                    "dataset": {
                        "name": "image_folder",
                        "root": str(data_root),
                        "split": "val",
                    }
                },
            }
        )
    )
    cfg = load_ab_test_config(path)
    assert cfg.baseline.mlflow_model_name == "shared"
    assert cfg.baseline.mlflow_model_alias == "production_ready"
    assert cfg.candidate.mlflow_model_alias == "challenger"
    assert cfg.promote is False


def test_load_ab_config_shared_name_with_versions(tmp_path: Path):
    data_root = _write_image_folder(tmp_path / "images")
    path = tmp_path / "ab_versions.yml"
    path.write_text(
        yaml.dump(
            {
                "experiment": {"name": "x", "output_dir": str(tmp_path / "o")},
                "model": {
                    "architecture": "efficientnet",
                    "variant": "efficientnet_b0",
                    "num_classes": 2,
                    "mlflow_model_name": "shared",
                },
                "baseline": {"mlflow_model_version": 1},
                "candidate": {"mlflow_model_version": 2},
                "eval": {
                    "dataset": {
                        "name": "image_folder",
                        "root": str(data_root),
                        "split": "val",
                    }
                },
            }
        )
    )
    cfg = load_ab_test_config(path)
    assert cfg.baseline.mlflow_model_name == "shared"
    assert cfg.baseline.mlflow_model_version == "1"
    assert cfg.baseline.mlflow_model_alias is None
    assert cfg.candidate.mlflow_model_version == "2"
    assert cfg.candidate.mlflow_model_alias is None


def test_ab_pipeline_smoke(ab_setup, mlflow_env):
    cfg = load_ab_test_config(ab_setup["write_cfg"](promote=False))
    summary = run_ab_test(cfg)
    assert summary["mlflow_run_id"]
    assert "challenger_wins" in summary
    assert (Path(cfg.experiment.output_dir) / "ab_test_report.json").exists()
    runs = search_runs_by_stage(STAGE_AB_TEST)
    assert runs
    assert runs[0].tags["stage"] == "ab_test"
    assert "baseline_model_uri" in runs[0].tags
    assert "candidate_model_uri" in runs[0].tags


def test_detection_ab_refuses_promote():
    cfg = ABTestConfig(
        experiment=ABExperimentConfig(name="det_ab", output_dir="/tmp/unused"),
        architecture="yolo",
        variant="yolov8n",
        num_classes=None,
        baseline=ABModelSide(mlflow_model_uri="models:/x/1"),
        candidate=ABModelSide(mlflow_model_uri="models:/x/2"),
        eval=ValidateEvalConfig(
            dataset=DatasetSpec(name="image_folder", root=None, split="val"),
            transforms_recipe="imagenet_classify",
            image_size=640,
            batch_size=16,
            num_workers=0,
            yolo_data_yaml="data.yaml",
        ),
        promote=True,
    )
    with pytest.raises(RuntimeError, match="Detection A/B cannot promote"):
        run_ab_test(cfg)


def test_ab_promote_moves_production_ready(ab_setup, mlflow_env):
    win = ABDecision(
        challenger_wins=True,
        primary_metric="top1",
        baseline_primary=0.1,
        candidate_primary=0.9,
        delta_primary=0.8,
        pvalue_primary=0.001,
        alpha=0.05,
        gates_passed=True,
    )
    cfg = load_ab_test_config(ab_setup["write_cfg"](promote=True))
    with patch(
        "models.validation.ab_pipeline.decide_winner",
        return_value=win,
    ):
        summary = run_ab_test(cfg)
    assert summary["promoted"] is True
    assert summary["production_ready_uri"] == "models:/ab_demo/production_ready"
    client = MlflowClient()
    mv = client.get_model_version_by_alias("ab_demo", ALIAS_PRODUCTION_READY)
    assert str(mv.version) == "2"
    with pytest.raises(MlflowException):
        client.get_model_version_by_alias("ab_demo", ALIAS_CHALLENGER)

    run = client.get_run(summary["mlflow_run_id"])
    assert run.data.metrics.get("promoted") == 1.0
    report = json.loads(
        (Path(cfg.experiment.output_dir) / "ab_test_report.json").read_text()
    )
    assert report["promoted"] is True
    assert report["production_ready_uri"] == "models:/ab_demo/production_ready"


def test_ab_no_promote_when_loses(ab_setup, mlflow_env):
    lose = ABDecision(
        challenger_wins=False,
        primary_metric="top1",
        baseline_primary=0.9,
        candidate_primary=0.1,
        delta_primary=-0.8,
        pvalue_primary=1.0,
        alpha=0.05,
        gates_passed=True,
        reasons=["no improve"],
    )
    with patch(
        "models.validation.ab_pipeline.decide_winner",
        return_value=lose,
    ):
        summary = run_ab_test(
            load_ab_test_config(ab_setup["write_cfg"](promote=True))
        )
    assert summary["promoted"] is False
    client = MlflowClient()
    mv = client.get_model_version_by_alias("ab_demo", ALIAS_PRODUCTION_READY)
    assert str(mv.version) == "1"


def test_ab_cli_exit_codes(ab_setup, mlflow_env):
    lose = ABDecision(
        challenger_wins=False,
        primary_metric="top1",
        baseline_primary=0.5,
        candidate_primary=0.4,
        delta_primary=-0.1,
        pvalue_primary=1.0,
        alpha=0.05,
        gates_passed=True,
        reasons=["x"],
    )
    with patch("models.validation.ab_pipeline.decide_winner", return_value=lose):
        code = ab_main(["--config", str(ab_setup["write_cfg"](promote=False))])
    assert code == 1
