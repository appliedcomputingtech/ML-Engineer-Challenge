"""Pipeline smoke tests for drift detection with tmp MLflow."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from models.drift import main as drift_main
from models.mlflow_tracking.client import (
    configure_mlflow,
    log_artifact,
    log_metrics,
    start_run,
)
from models.mlflow_tracking.lineage import STAGE_DRIFT, STAGE_VALIDATE
from models.mlflow_tracking.search import search_runs_by_stage
from models.optimization.formats import write_json
from models.validation.drift_config import load_drift_config
from models.validation.drift_pipeline import run_drift


def _seed_passing_validate_run(
    tmp_path: Path,
    *,
    scores: np.ndarray,
    label_counts: list[int],
    model_uri: str = "models:/drift_demo/1",
) -> str:
    edges = np.linspace(0.0, 1.0, 11)
    counts, _ = np.histogram(scores, bins=edges)
    hist = {
        "n_bins": 10,
        "bin_edges": edges.tolist(),
        "counts": counts.astype(int).tolist(),
        "n_samples": int(scores.size),
        "predicted_label_counts": label_counts,
        # Raw scores enable a fair KS vs the current window (same sample).
        "scores": scores.tolist(),
    }
    hist_path = tmp_path / "score_histogram.json"
    write_json(hist_path, hist)
    cm = np.zeros((len(label_counts), len(label_counts)), dtype=int)
    for c, n in enumerate(label_counts):
        cm[c, c] = n
    cm_path = tmp_path / "confusion_matrix.json"
    write_json(cm_path, {"confusion_matrix": cm.tolist()})

    with start_run(
        run_name="drift_ref_validate",
        tags={
            "stage": STAGE_VALIDATE,
            "candidate_model_uri": model_uri,
            "model_type": "classification",
            "architecture": "efficientnet",
            "variant": "efficientnet_b0",
        },
        params={"model_uri": model_uri},
    ) as run:
        log_metrics({"validation_passed": 1, "top1": 0.9})
        log_artifact(hist_path, artifact_path="metrics")
        log_artifact(cm_path, artifact_path="metrics")
        return run.info.run_id


@pytest.fixture
def drift_env(tmp_path: Path, mlflow_env: Path):
    configure_mlflow()
    rng = np.random.default_rng(0)
    scores = rng.uniform(0.45, 0.55, size=200)
    labels = [50, 50, 50, 50]
    run_id = _seed_passing_validate_run(
        tmp_path, scores=scores, label_counts=labels
    )
    preds = np.concatenate([np.full(50, i, dtype=np.int64) for i in range(4)])
    scores_path = tmp_path / "current_scores.npy"
    preds_path = tmp_path / "current_preds.npy"
    np.save(scores_path, scores)
    np.save(preds_path, preds)

    def write_cfg(
        *,
        scores_file: Path,
        preds_file: Path,
        max_psi: float = 0.25,
        reference_run_id: str | None = run_id,
    ) -> Path:
        path = tmp_path / f"drift_{scores_file.stem}.yml"
        payload = {
            "experiment": {
                "name": "drift_demo",
                "output_dir": str(tmp_path / f"out_{scores_file.stem}"),
                "device": "cpu",
            },
            "model": {
                "architecture": "efficientnet",
                "variant": "efficientnet_b0",
                "num_classes": 4,
                "mlflow_model_uri": "models:/drift_demo/1",
            },
            "current": {
                "scores_path": str(scores_file),
                "predictions_path": str(preds_file),
            },
            "thresholds": {"max_psi": max_psi, "alpha": 0.05},
        }
        if reference_run_id:
            payload["reference_run_id"] = reference_run_id
        path.write_text(yaml.dump(payload))
        return path

    return {
        "run_id": run_id,
        "scores": scores,
        "preds": preds,
        "scores_path": scores_path,
        "preds_path": preds_path,
        "write_cfg": write_cfg,
        "tmp_path": tmp_path,
    }


def test_drift_pipeline_no_drift(drift_env, mlflow_env):
    cfg = load_drift_config(
        drift_env["write_cfg"](
            scores_file=drift_env["scores_path"],
            preds_file=drift_env["preds_path"],
        )
    )
    summary = run_drift(cfg)
    assert summary["drift_detected"] == 0
    assert summary["reference_run_id"] == drift_env["run_id"]
    assert (Path(cfg.experiment.output_dir) / "drift_report.json").exists()
    runs = search_runs_by_stage(STAGE_DRIFT)
    assert runs
    assert runs[0].metrics.get("drift_detected") == 0.0


def test_drift_pipeline_detects_shift(drift_env, mlflow_env):
    shifted = np.clip(drift_env["scores"] + 0.4, 0.0, 1.0)
    bad_preds = np.concatenate(
        [np.full(20, 0), np.full(20, 1), np.full(80, 2), np.full(80, 3)]
    )
    scores_path = drift_env["tmp_path"] / "shifted_scores.npy"
    preds_path = drift_env["tmp_path"] / "shifted_preds.npy"
    np.save(scores_path, shifted)
    np.save(preds_path, bad_preds)
    cfg = load_drift_config(
        drift_env["write_cfg"](
            scores_file=scores_path,
            preds_file=preds_path,
            max_psi=0.05,
        )
    )
    summary = run_drift(cfg)
    assert summary["drift_detected"] == 1
    assert any(t["failed"] for t in summary["tests"])


def test_drift_cli_exit_codes(drift_env, mlflow_env):
    ok_cfg = drift_env["write_cfg"](
        scores_file=drift_env["scores_path"],
        preds_file=drift_env["preds_path"],
    )
    assert drift_main(["--config", str(ok_cfg)]) == 0

    shifted = np.clip(drift_env["scores"] + 0.4, 0.0, 1.0)
    bad_preds = np.concatenate(
        [np.full(20, 0), np.full(20, 1), np.full(80, 2), np.full(80, 3)]
    )
    scores_path = drift_env["tmp_path"] / "cli_shift.npy"
    preds_path = drift_env["tmp_path"] / "cli_preds.npy"
    np.save(scores_path, shifted)
    np.save(preds_path, bad_preds)
    bad_cfg = drift_env["write_cfg"](
        scores_file=scores_path,
        preds_file=preds_path,
        max_psi=0.05,
    )
    assert drift_main(["--config", str(bad_cfg)]) == 1


def test_load_drift_config_requires_current(tmp_path: Path):
    path = tmp_path / "bad.yml"
    path.write_text(
        yaml.dump(
            {
                "experiment": {"name": "x", "output_dir": str(tmp_path / "o")},
                "model": {
                    "architecture": "efficientnet",
                    "variant": "efficientnet_b0",
                    "num_classes": 2,
                    "mlflow_model_name": "demo",
                },
                "current": {},
            }
        )
    )
    with pytest.raises(ValueError, match="current requires"):
        load_drift_config(path)


def test_load_drift_config_embedding_model_pretrained(tmp_path: Path):
    from models.validation.drift_config import embedding_model_identity

    path = tmp_path / "emb.yml"
    # Minimal image_folder so resolve_dataset_root accepts the eval block.
    root = tmp_path / "imgs"
    (root / "c0").mkdir(parents=True)
    path.write_text(
        yaml.dump(
            {
                "experiment": {"name": "x", "output_dir": str(tmp_path / "o")},
                "embedding_model": {
                    "architecture": "efficientnet",
                    "variant": "efficientnet_b0",
                    "pretrained": True,
                },
                "current": {
                    "eval": {
                        "dataset": {
                            "name": "image_folder",
                            "root": str(root),
                            "split": "val",
                        },
                        "transforms": {
                            "name": "imagenet_classify",
                            "version": "1",
                        },
                        "num_workers": 0,
                    }
                },
                "include_prediction_drift": False,
            }
        )
    )
    cfg = load_drift_config(path)
    assert cfg.embedding_model is not None
    assert cfg.embedding_model.pretrained is True
    assert cfg.prediction_model is None
    assert (
        embedding_model_identity(cfg.embedding_model)
        == "pretrained:efficientnet/efficientnet_b0"
    )


def _seed_embedding_validate_run(
    tmp_path: Path,
    *,
    raw_embeddings: np.ndarray,
    model_uri: str = "models:/drift_emb_demo/1",
    embedding_model_uri: str | None = None,
) -> tuple[str, np.ndarray, object]:
    from models.validation.embeddings import (
        fit_embedding_reference,
        save_embedding_reference,
    )

    emb_uri = embedding_model_uri or model_uri
    artifacts = fit_embedding_reference(
        raw_embeddings,
        n_components=4,
        n_bins=8,
        n_clusters=3,
        random_state=0,
    )
    save_embedding_reference(tmp_path, artifacts)
    # Minimal score histogram so secondary path can stay quiet.
    edges = np.linspace(0.0, 1.0, 11)
    scores = np.full(raw_embeddings.shape[0], 0.5)
    counts, _ = np.histogram(scores, bins=edges)
    hist_path = tmp_path / "score_histogram.json"
    write_json(
        hist_path,
        {
            "n_bins": 10,
            "bin_edges": edges.tolist(),
            "counts": counts.astype(int).tolist(),
            "n_samples": int(scores.size),
            "predicted_label_counts": [scores.size],
            "scores": scores.tolist(),
        },
    )
    with start_run(
        run_name="drift_emb_ref_validate",
        tags={
            "stage": STAGE_VALIDATE,
            "candidate_model_uri": model_uri,
            "embedding_model_uri": emb_uri,
            "model_type": "classification",
            "architecture": "efficientnet",
            "variant": "efficientnet_b0",
        },
        params={"model_uri": model_uri},
    ) as run:
        log_metrics({"validation_passed": 1, "top1": 0.9})
        for name in (
            "reference_embeddings.npy",
            "pca.npz",
            "embedding_psi_bins.json",
            "cluster_centers.npy",
            "cluster_counts.json",
            "embedding_reference.json",
            "score_histogram.json",
        ):
            log_artifact(tmp_path / name, artifact_path="metrics")
        return run.info.run_id, raw_embeddings, artifacts


def test_load_drift_config_prediction_drift_defaults_off(tmp_path: Path):
    path = tmp_path / "pred_default.yml"
    path.write_text(
        yaml.dump(
            {
                "experiment": {"name": "x", "output_dir": str(tmp_path / "o")},
                "embedding_model": {
                    "architecture": "efficientnet",
                    "variant": "efficientnet_b0",
                    "pretrained": True,
                },
                "current": {
                    "embeddings_path": str(tmp_path / "e.npy"),
                },
            }
        )
    )
    cfg = load_drift_config(path)
    assert cfg.include_prediction_drift is False


def test_find_latest_validate_matches_alias_to_version(
    tmp_path: Path, mlflow_env: Path, catalog_db: Path
):
    from models.db.catalog_models import attach_mlflow_mirror, register_trained_model
    from models.db.session import get_session
    from models.db.repositories.models import set_alias as catalog_set_alias
    from models.validation.drift_reference import find_latest_passing_validate_run
    from tests.models.conftest import register_local_checkpoint

    configure_mlflow()
    ckpt = tmp_path / "encoder.pt"
    ckpt.write_bytes(b"weights")
    version_uri = register_local_checkpoint("drift_alias_demo", ckpt)
    row = register_trained_model(
        name="drift_alias_demo",
        model_type="classification",
        artifact_uri=str(ckpt),
        architecture="efficientnet",
        variant="efficientnet_b0",
    )
    assert row is not None
    attach_mlflow_mirror(row.id, mlflow_model_uri=version_uri, registry_version="1")
    with get_session() as session:
        catalog_set_alias(session, row.id, "production_ready")
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(40, 8))
    run_id, _, _ = _seed_embedding_validate_run(
        tmp_path,
        raw_embeddings=raw,
        model_uri=version_uri,
        embedding_model_uri=version_uri,
    )
    found = find_latest_passing_validate_run(
        embedding_model_uri="models:/drift_alias_demo/production_ready"
    )
    assert found.run_id == run_id
    found_catalog = find_latest_passing_validate_run(
        embedding_model_uri="catalog:drift_alias_demo/production_ready"
    )
    assert found_catalog.run_id == run_id


def test_drift_pipeline_embedding_no_drift(tmp_path: Path, mlflow_env: Path):
    configure_mlflow()
    rng = np.random.default_rng(4)
    raw = rng.normal(size=(120, 10))
    run_id, _raw, _artifacts = _seed_embedding_validate_run(
        tmp_path, raw_embeddings=raw
    )
    emb_path = tmp_path / "current_emb.npy"
    np.save(emb_path, raw)
    cfg_path = tmp_path / "emb_drift.yml"
    cfg_path.write_text(
        yaml.dump(
            {
                "experiment": {
                    "name": "drift_emb_demo",
                    "output_dir": str(tmp_path / "out_emb"),
                    "device": "cpu",
                },
                "embedding_model": {
                    "architecture": "efficientnet",
                    "variant": "efficientnet_b0",
                    "pretrained": True,
                },
                "current": {"embeddings_path": str(emb_path)},
                "reference_run_id": run_id,
                # Default include_prediction_drift=false: score_histogram on the
                # validate reference must not force prediction scores.
                "thresholds": {
                    "max_psi": 0.5,
                    "alpha": 0.01,
                    "max_ks_frac_failed": 0.5,
                },
            }
        )
    )
    summary = run_drift(load_drift_config(cfg_path))
    assert summary["drift_detected"] == 0
    assert summary["mode"] == "embedding"
    assert summary["include_prediction_drift"] is False
    assert any(t["name"] == "psi_embedding" for t in summary["tests"])
    assert summary["embedding_model_uri"] == "pretrained:efficientnet/efficientnet_b0"


def test_drift_pipeline_embedding_detects_shift(tmp_path: Path, mlflow_env: Path):
    configure_mlflow()
    rng = np.random.default_rng(5)
    raw = rng.normal(size=(120, 10))
    run_id, _raw, _artifacts = _seed_embedding_validate_run(
        tmp_path, raw_embeddings=raw
    )
    shifted = raw + 4.0
    emb_path = tmp_path / "shifted_emb.npy"
    np.save(emb_path, shifted)
    cfg_path = tmp_path / "emb_drift_bad.yml"
    cfg_path.write_text(
        yaml.dump(
            {
                "experiment": {
                    "name": "drift_emb_demo",
                    "output_dir": str(tmp_path / "out_emb_bad"),
                    "device": "cpu",
                },
                "embedding_model": {
                    "architecture": "efficientnet",
                    "variant": "efficientnet_b0",
                    "pretrained": True,
                },
                "current": {"embeddings_path": str(emb_path)},
                "reference_run_id": run_id,
                "thresholds": {
                    "max_psi": 0.05,
                    "alpha": 0.05,
                    "max_ks_frac_failed": 0.05,
                },
            }
        )
    )
    summary = run_drift(load_drift_config(cfg_path))
    assert summary["drift_detected"] == 1
