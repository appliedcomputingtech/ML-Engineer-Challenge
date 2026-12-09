"""Optimize via MLflow model URI / registry identity."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from mlflow import MlflowClient

from models.architectures.efficientnet import EfficientNetModel
from models.mlflow_tracking.client import configure_mlflow, log_artifact, start_run
from models.mlflow_tracking.lineage import CHECKPOINT_ARTIFACT_PATH, STAGE_OPTIMIZE
from models.mlflow_tracking.registry import register_checkpoint
from models.mlflow_tracking.resolve import (
    model_uris_match,
    parse_models_uri,
    resolve_optimize_checkpoint,
)
from models.optimization.config import load_optimize_config
from models.optimization.pipeline import optimize_from_path, run_optimize
from models.optimization.tensorrt_utils import TensorRTStatus


@pytest.fixture
def registered_eff_checkpoint(tmp_path: Path, mlflow_env: Path) -> tuple[str, Path]:
    """Train-like register of a tiny EfficientNet checkpoint; return model URI."""
    configure_mlflow()
    model = EfficientNetModel(
        variant="efficientnet_b0",
        num_classes=5,
        pretrained=False,
        device="cpu",
    )
    ckpt = tmp_path / "best.pt"
    model.save(str(ckpt))

    with start_run(run_name="opt_src", tags={"stage": "train"}) as run:
        log_artifact(ckpt, artifact_path=CHECKPOINT_ARTIFACT_PATH)
        run_id = run.info.run_id
    registered = register_checkpoint(name="eff_opt_src", run_id=run_id)
    return registered.model_uri, ckpt


def test_parse_models_uri():
    assert parse_models_uri("models:/demo/3") == ("demo", "3", None)
    assert parse_models_uri("models:/demo/production_ready") == ("demo", None, "production_ready")
    with pytest.raises(ValueError, match="Unsupported model URI"):
        parse_models_uri("runs:/abc/checkpoints")


def test_model_uris_match_exact_and_version():
    assert model_uris_match("models:/demo/1", "models:/demo/1")
    assert not model_uris_match("models:/demo/1", "models:/demo/2")
    assert not model_uris_match(
        "pretrained:efficientnet/efficientnet_b0",
        "models:/demo/1",
    )
    assert model_uris_match(
        "pretrained:efficientnet/efficientnet_b0",
        "pretrained:efficientnet/efficientnet_b0",
    )


def test_model_uris_match_alias_to_version(
    registered_eff_checkpoint, mlflow_env: Path, catalog_db: Path
):
    from models.db.catalog_models import attach_mlflow_mirror, register_trained_model
    from models.db.session import get_session
    from models.db.repositories.models import set_alias as catalog_set_alias

    model_uri, ckpt = registered_eff_checkpoint
    row = register_trained_model(
        name="eff_opt_src",
        model_type="classification",
        artifact_uri=str(ckpt),
        architecture="efficientnet",
        variant="efficientnet_b0",
    )
    assert row is not None
    attach_mlflow_mirror(row.id, mlflow_model_uri=model_uri, registry_version="1")
    with get_session() as session:
        catalog_set_alias(session, row.id, "production_ready")
    assert model_uris_match(model_uri, "models:/eff_opt_src/production_ready")
    assert model_uris_match(model_uri, "catalog:eff_opt_src/production_ready")
    assert not model_uris_match(
        "models:/eff_opt_src/production_ready", "models:/other/1"
    )


def test_resolve_prefers_explicit_weights_over_mlflow(
    registered_eff_checkpoint, tmp_path: Path, mlflow_env: Path
):
    model_uri, _ckpt = registered_eff_checkpoint
    weights = tmp_path / "local.pt"
    weights.write_bytes(b"x")
    resolved = resolve_optimize_checkpoint(
        weights_path=str(weights),
        download_dir=tmp_path / "dl",
        mlflow_model_uri=model_uri,
    )
    assert resolved.source == "weights_path"
    assert resolved.weights_path == str(weights.resolve())
    assert resolved.model_uri == model_uri
    assert resolved.source_run_id
    assert resolved.registered_name == "eff_opt_src"
    assert resolved.version == "1"


def test_resolve_weights_override_resolves_name_only_lineage(
    registered_eff_checkpoint, tmp_path: Path, mlflow_env: Path
):
    model_uri, _ckpt = registered_eff_checkpoint
    weights = tmp_path / "local.pt"
    weights.write_bytes(b"x")
    resolved = resolve_optimize_checkpoint(
        weights_path=str(weights),
        download_dir=tmp_path / "dl",
        mlflow_model_name="eff_opt_src",
    )
    assert resolved.source == "weights_path"
    assert resolved.weights_path == str(weights.resolve())
    assert resolved.model_uri == model_uri
    assert resolved.source_run_id
    assert resolved.registered_name == "eff_opt_src"


def test_optimize_from_mlflow_uri(
    registered_eff_checkpoint, tmp_path: Path, mlflow_env
):
    model_uri, _ckpt = registered_eff_checkpoint
    out_dir = tmp_path / "artifacts"
    cfg = {
        "experiment": {"name": "eff_mlflow_opt", "output_dir": str(out_dir)},
        "model": {
            "architecture": "efficientnet",
            "variant": "efficientnet_b0",
            "num_classes": 5,
            "mlflow_model_uri": model_uri,
        },
        "export": {
            "formats": ["onnx"],
            "image_size": 64,
            "batch_size": 1,
            "opset": 18,
        },
        "calibration": {},
    }
    config_path = tmp_path / "opt.yml"
    config_path.write_text(yaml.safe_dump(cfg))
    config = load_optimize_config(config_path)
    assert config.model.weights_path is None
    assert config.model.mlflow_model_uri == model_uri

    unavailable = TensorRTStatus(
        available=False,
        reason="CUDA is not available",
        cuda_available=False,
    )
    with patch(
        "models.optimization.tensorrt_utils.probe_tensorrt",
        return_value=unavailable,
    ):
        summary = run_optimize(config)

    assert summary["weights_source"] == "mlflow"
    assert summary["mlflow_model_uri"] == model_uri
    assert summary.get("mlflow_run_id")
    assert Path(summary["export_dir"], "model.onnx").exists()

    manifest_data = json.loads(
        (Path(summary["export_dir"]) / "manifest.json").read_text()
    )
    assert manifest_data["weights_resolution"]["source"] == "mlflow"
    assert manifest_data["weights_resolution"]["source_run_id"]

    client = MlflowClient()
    run = client.get_run(summary["mlflow_run_id"])
    assert run.data.tags.get("stage") == STAGE_OPTIMIZE
    assert run.data.tags.get("source_run_id")


def test_optimize_from_path_model_uri_override(
    registered_eff_checkpoint, tmp_path: Path, mlflow_env
):
    model_uri, _ = registered_eff_checkpoint
    out_dir = tmp_path / "artifacts"
    cfg = {
        "experiment": {"name": "eff_cli_uri", "output_dir": str(out_dir)},
        "model": {
            "architecture": "efficientnet",
            "variant": "efficientnet_b0",
            "num_classes": 5,
            "weights_path": None,
            "mlflow_model_uri": "models:/test_model/1",
        },
        "export": {"formats": ["onnx"], "image_size": 64},
        "calibration": {},
    }
    config_path = tmp_path / "opt.yml"
    config_path.write_text(yaml.safe_dump(cfg))

    unavailable = TensorRTStatus(
        available=False,
        reason="CUDA is not available",
        cuda_available=False,
    )
    with patch(
        "models.optimization.tensorrt_utils.probe_tensorrt",
        return_value=unavailable,
    ):
        summary = optimize_from_path(config_path, model_uri=model_uri)

    assert summary["weights_source"] == "mlflow"
    assert Path(summary["export_dir"], "model.onnx").exists()
