"""Integration tests for A/B pipeline + optional promote."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from mlflow import MlflowClient
from PIL import Image

from models.ab_test import main as ab_main
from models.architectures.efficientnet import EfficientNetModel
from models.db.catalog_models import register_trained_model
from models.db.repositories.models import set_alias as catalog_set_alias
from models.db.resolve_model import resolve_model
from models.db.session import get_session
from models.mlflow_tracking.client import configure_mlflow, log_artifact, start_run
from models.mlflow_tracking.lineage import (
    ALIAS_CHALLENGER,
    ALIAS_PRODUCTION_READY,
    CHECKPOINT_ARTIFACT_PATH,
    STAGE_AB_TEST,
)
from models.mlflow_tracking.registry import register_checkpoint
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


def _register_ckpt(tmp_path: Path, name: str) -> tuple[str, Path]:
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
    uri = register_checkpoint(name=name, run_id=run_id).model_uri
    return uri, ckpt


@pytest.fixture
def ab_setup(tmp_path: Path, mlflow_env: Path, catalog_db: Path):
    configure_mlflow()
    data_root = _write_image_folder(tmp_path / "images")
    from tests.models.conftest import register_folder_dataset

    dataset_id = register_folder_dataset(data_root, "ab_mlflow_folder")
    # Two versions under the same registered name.
    uri_v1, ckpt1 = _register_ckpt(tmp_path, "ab_demo")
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
    registered_v2 = register_checkpoint(name="ab_demo", run_id=run_id)
    uri_v2 = registered_v2.model_uri

    row1 = register_trained_model(
        name="ab_demo",
        model_type="classification",
        artifact_uri=str(ckpt1),
        architecture="efficientnet",
        variant="efficientnet_b0",
    )
    row2 = register_trained_model(
        name="ab_demo",
        model_type="classification",
        artifact_uri=str(ckpt2),
        architecture="efficientnet",
        variant="efficientnet_b0",
    )
    assert row1 and row2
    from models.db.catalog_models import attach_mlflow_mirror

    attach_mlflow_mirror(
        row1.id,
        mlflow_model_uri=uri_v1,
        registry_version="1",
    )
    attach_mlflow_mirror(
        row2.id,
        mlflow_model_uri=uri_v2,
        registry_version="2",
    )
    with get_session() as session:
        catalog_set_alias(session, row1.id, ALIAS_PRODUCTION_READY)
        catalog_set_alias(session, row2.id, ALIAS_CHALLENGER)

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
        "row1_id": str(row1.id),
        "row2_id": str(row2.id),
    }


def test_load_ab_config_shared_name(tmp_path: Path, catalog_db: Path):
    data_root = _write_image_folder(tmp_path / "images")
    from tests.models.conftest import register_folder_dataset

    dataset_id = register_folder_dataset(data_root, "ab_shared")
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
                    "dataset": {"dataset_id": dataset_id, "split": "val"},
                    "transforms": {"name": "imagenet_classify", "version": "1"},
                },
            }
        )
    )
    cfg = load_ab_test_config(path)
    assert cfg.baseline.mlflow_model_name == "shared"
    assert cfg.baseline.mlflow_model_alias == "production_ready"
    assert cfg.candidate.mlflow_model_alias == "challenger"
    assert cfg.promote is False


def test_load_ab_config_shared_name_with_versions(tmp_path: Path, catalog_db: Path):
    data_root = _write_image_folder(tmp_path / "images")
    from tests.models.conftest import register_folder_dataset

    dataset_id = register_folder_dataset(data_root, "ab_versions")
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
                    "dataset": {"dataset_id": dataset_id, "split": "val"},
                    "transforms": {"name": "imagenet_classify", "version": "1"},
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


def test_ab_pipeline_smoke(ab_setup, mlflow_env, catalog_db):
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


def test_ab_promote_moves_production_ready(ab_setup, mlflow_env, catalog_db):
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
    assert summary["production_ready_uri"] == "catalog:ab_demo/production_ready"
    winner = resolve_model(name="ab_demo", alias="production_ready")
    assert winner.model_id == ab_setup["row2_id"]
    with pytest.raises(FileNotFoundError):
        resolve_model(name="ab_demo", alias="challenger")

    client = MlflowClient()
    run = client.get_run(summary["mlflow_run_id"])
    assert run.data.metrics.get("promoted") == 1.0
    report = json.loads(
        (Path(cfg.experiment.output_dir) / "ab_test_report.json").read_text()
    )
    assert report["promoted"] is True
    assert report["production_ready_uri"] == "catalog:ab_demo/production_ready"


def test_ab_no_promote_when_loses(ab_setup, mlflow_env, catalog_db):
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
    winner = resolve_model(name="ab_demo", alias="production_ready")
    assert winner.model_id == ab_setup["row1_id"]


def test_ab_cli_exit_codes(ab_setup, mlflow_env, catalog_db):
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
        code = ab_main(
            [
                "--config",
                str(ab_setup["write_cfg"](promote=False)),
                "--allow-dirty",
            ]
        )
    assert code == 1
