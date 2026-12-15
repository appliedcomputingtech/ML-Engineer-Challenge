"""Later-job YAML contracts, snapshots, hashes, and dirty-tree gates."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from models.ab_test import main as ab_main
from models.db.repositories.files import (
    CatalogFileNotFoundError,
    get_file_by_kind_sha256,
)
from models.db.repositories.job_runs import list_job_runs
from models.db.session import get_session
from models.drift import main as drift_main
from models.job_cli import main as job_cli_main
from models.job_lineage import (
    RESOLVED_CONFIG_NAME,
    SUBMITTED_CONFIG_NAME,
    catalog_job_artifacts,
    infer_job_stage,
    persist_job_end,
    persist_job_start,
)
from models.optimization.config import load_optimize_config
from models.optimization.formats import ExportResult
from models.optimization.pipeline import run_optimize
from models.optimize import main as optimize_main
from models.regression import main as regression_main
from models.training.git_state import GitState
from models.validate import main as validate_main
from models.validation.ab_config import load_ab_test_config
from models.validation.config import load_validate_config
from models.validation.drift_config import load_drift_config
from models.validation.regression_config import load_regression_config
from tests.models.conftest import register_folder_dataset


def _write_image_folder(root: Path) -> Path:
    from PIL import Image

    for cls in ("a", "b"):
        folder = root / cls
        folder.mkdir(parents=True)
        Image.new("RGB", (32, 32), color=(8, 16, 24)).save(folder / "0.png")
    return root


def _optimize_base(tmp_path: Path, weights: Path) -> dict:
    return {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": {
            "architecture": "efficientnet",
            "variant": "efficientnet_b0",
            "num_classes": 2,
            "weights_path": str(weights),
            "mlflow_model_uri": "models:/test_model/1",
        },
        "export": {"formats": ["onnx"]},
        "calibration": {},
    }


def _eval_block(dataset_id: str) -> dict:
    return {
        "dataset": {"dataset_id": dataset_id, "split": "val"},
        "transforms": {"name": "imagenet_classify", "version": "1"},
    }


def test_optimize_rejects_unknown_keys(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"x")
    payload = _optimize_base(tmp_path, weights)
    payload["extra"] = True
    path = tmp_path / "opt.yml"
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError, match="Unknown config key"):
        load_optimize_config(path)


def test_validate_rejects_unknown_keys(tmp_path: Path, catalog_db: Path):
    data_root = _write_image_folder(tmp_path / "images")
    dataset_id = register_folder_dataset(data_root, "job_val")
    payload = {
        "experiment": {"name": "v", "output_dir": str(tmp_path / "o")},
        "model": {
            "architecture": "efficientnet",
            "variant": "efficientnet_b0",
            "num_classes": 2,
            "mlflow_model_uri": "models:/x/1",
        },
        "eval": _eval_block(dataset_id),
        "surprise": 1,
    }
    path = tmp_path / "val.yml"
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError, match="Unknown config key"):
        load_validate_config(path)


def test_ab_rejects_unknown_keys(tmp_path: Path, catalog_db: Path):
    data_root = _write_image_folder(tmp_path / "images")
    dataset_id = register_folder_dataset(data_root, "job_ab")
    payload = {
        "experiment": {"name": "a", "output_dir": str(tmp_path / "o")},
        "model": {
            "architecture": "efficientnet",
            "variant": "efficientnet_b0",
            "num_classes": 2,
        },
        "baseline": {"mlflow_model_uri": "models:/x/1"},
        "candidate": {"mlflow_model_uri": "models:/x/2"},
        "eval": _eval_block(dataset_id),
        "warmup": True,
    }
    path = tmp_path / "ab.yml"
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError, match="Unknown config key"):
        load_ab_test_config(path)


def test_drift_rejects_unknown_keys(tmp_path: Path):
    payload = {
        "experiment": {"name": "d", "output_dir": str(tmp_path / "o")},
        "current": {"scores_path": str(tmp_path / "s.npy")},
        "mystery": 1,
    }
    path = tmp_path / "drift.yml"
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError, match="Unknown config key"):
        load_drift_config(path)


def test_regression_rejects_unknown_keys(tmp_path: Path, catalog_db: Path):
    data_root = _write_image_folder(tmp_path / "images")
    dataset_id = register_folder_dataset(data_root, "job_reg")
    payload = {
        "experiment": {"name": "r", "output_dir": str(tmp_path / "o")},
        "model": {
            "architecture": "efficientnet",
            "variant": "efficientnet_b0",
            "num_classes": 2,
        },
        "baseline": {"mlflow_model_uri": "models:/x/1"},
        "candidate": {"mlflow_model_uri": "models:/x/2"},
        "eval": _eval_block(dataset_id),
        "window": 3,
    }
    path = tmp_path / "reg.yml"
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError, match="Unknown config key"):
        load_regression_config(path)


def test_validate_requires_dataset_id(tmp_path: Path):
    payload = {
        "experiment": {"name": "v", "output_dir": str(tmp_path / "o")},
        "model": {
            "architecture": "efficientnet",
            "variant": "efficientnet_b0",
            "num_classes": 2,
            "mlflow_model_uri": "models:/x/1",
        },
        "eval": {
            "dataset": {"slug": "tiny_imagenet", "split": "val"},
            "transforms": {"name": "imagenet_classify", "version": "1"},
        },
    }
    path = tmp_path / "val.yml"
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError, match="Unknown config key"):
        load_validate_config(path)


def test_validate_rejects_name_root_fallback(tmp_path: Path):
    data_root = _write_image_folder(tmp_path / "images")
    payload = {
        "experiment": {"name": "v", "output_dir": str(tmp_path / "o")},
        "model": {
            "architecture": "efficientnet",
            "variant": "efficientnet_b0",
            "num_classes": 2,
            "mlflow_model_uri": "models:/x/1",
        },
        "eval": {
            "dataset": {
                "name": "image_folder",
                "root": str(data_root),
                "split": "val",
            },
            "transforms": {"name": "imagenet_classify", "version": "1"},
        },
    }
    path = tmp_path / "val.yml"
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError, match="Unknown config key"):
        load_validate_config(path)


def test_optimize_int8_requires_dataset_id(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"x")
    payload = _optimize_base(tmp_path, weights)
    payload["export"] = {"formats": ["onnx_int8"]}
    payload["calibration"] = {"dataset": {"split": "val"}}
    path = tmp_path / "opt.yml"
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError, match="dataset_id"):
        load_optimize_config(path)


def test_job_snapshot_and_artifact_hashes(tmp_path: Path, catalog_db: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    payload = _optimize_base(tmp_path, weights)
    path = tmp_path / "opt.yml"
    path.write_text(yaml.safe_dump(payload))
    config = load_optimize_config(path)
    out = Path(config.experiment.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    persist_job_start(config)
    assert (out / SUBMITTED_CONFIG_NAME).is_file()
    resolved = yaml.safe_load((out / RESOLVED_CONFIG_NAME).read_text())
    assert "git_dirty" in resolved
    assert "reproducible" in resolved

    onnx = out / "export" / "model.onnx"
    onnx.parent.mkdir(parents=True)
    onnx.write_bytes(b"onnx")
    report = out / "export" / "export_metrics.json"
    report.write_text("{}")
    hashes = catalog_job_artifacts(out)
    assert hashes
    from models.db.hashing import hash_local_file

    with get_session() as session:
        onnx_row = get_file_by_kind_sha256(
            session, "export", hash_local_file(onnx).sha256
        )
        report_row = get_file_by_kind_sha256(
            session, "report", hash_local_file(report).sha256
        )
        job_row = get_file_by_kind_sha256(
            session,
            "job_config",
            hash_local_file(out / SUBMITTED_CONFIG_NAME).sha256,
        )
    assert onnx_row is not None
    assert report_row is not None
    assert job_row is not None
    persist_job_end(out)
    npy = out / "reference_embeddings.npy"
    npy.write_bytes(b"npy")
    catalog_job_artifacts(out)
    with get_session() as session:
        assert get_file_by_kind_sha256(session, "report", hash_local_file(npy).sha256)


def test_optimize_pipeline_writes_snapshots(
    tmp_path: Path, catalog_db: Path, mlflow_env: Path
):
    from tests.models.conftest import register_local_checkpoint

    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    model_uri = register_local_checkpoint("job_pipe", weights)
    payload = _optimize_base(tmp_path, weights)
    payload["model"]["mlflow_model_uri"] = model_uri
    path = tmp_path / "opt.yml"
    path.write_text(yaml.safe_dump(payload))
    config = load_optimize_config(path)
    out = Path(config.experiment.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    export_dir = out / "export"
    leftover = out / "metrics.json"
    leftover.write_text('{"train": true}')

    def fake_export(_config):
        export_dir.mkdir(parents=True, exist_ok=True)
        onnx = export_dir / "model.onnx"
        onnx.write_bytes(b"onnx")
        return ExportResult(
            artifacts={"onnx_fp32": str(onnx)},
            skipped={},
            metrics={"files": {"model.onnx": {"size_mb": 0.1}}},
        )

    with (
        patch(
            "models.optimization.pipeline.export_classifier",
            side_effect=fake_export,
        ),
        patch(
            "models.optimization.tensorrt_utils.probe_tensorrt",
            return_value=type(
                "Status",
                (),
                {
                    "available": False,
                    "reason": "n/a",
                    "cuda_available": False,
                },
            )(),
        ),
    ):
        run_optimize(config)

    assert (out / SUBMITTED_CONFIG_NAME).is_file()
    assert (out / RESOLVED_CONFIG_NAME).is_file()
    with get_session() as session:
        from models.db.hashing import hash_local_file

        assert get_file_by_kind_sha256(
            session,
            "export",
            hash_local_file(export_dir / "model.onnx").sha256,
        )
        assert get_file_by_kind_sha256(
            session, "weights", hash_local_file(weights).sha256
        )
        leftover_hash = hash_local_file(leftover).sha256
        try:
            get_file_by_kind_sha256(session, "report", leftover_hash)
            leftover_cataloged = True
        except CatalogFileNotFoundError:
            leftover_cataloged = False
        runs = list_job_runs(session, stage="optimize")
    assert leftover_cataloged is False
    assert runs
    assert runs[0].status == "succeeded"
    resolved = yaml.safe_load((out / RESOLVED_CONFIG_NAME).read_text())
    assert resolved["weights_resolution"]["weights_path"]


@pytest.mark.parametrize(
    "cli_main,module",
    [
        (optimize_main, "models.optimize"),
        (validate_main, "models.validate"),
        (ab_main, "models.ab_test"),
        (drift_main, "models.drift"),
        (regression_main, "models.regression"),
    ],
)
def test_later_job_cli_refuses_dirty_tree(cli_main, module, tmp_path, capsys):
    cfg = tmp_path / "job.yml"
    cfg.write_text("experiment: {name: x}\n")
    with patch(
        f"{module}.inspect_job_git",
        return_value=None,
    ):
        assert cli_main(["--config", str(cfg)]) == 1
    assert "dirty git tree" in capsys.readouterr().out


def test_inspect_job_git_allows_clean_tree():
    from models.job_lineage import inspect_job_git

    with patch(
        "models.job_lineage.inspect_git",
        return_value=GitState(sha="abc", dirty=False),
    ):
        result = inspect_job_git(allow_dirty=False)
    assert result is not None
    git, reproducible = result
    assert git.sha == "abc"
    assert reproducible is True


def test_infer_job_stage_rejects_unknown():
    with pytest.raises(ValueError, match="Cannot infer job stage"):
        infer_job_stage(object())


def test_persist_job_end_without_handle(tmp_path: Path, catalog_db: Path):
    persist_job_end(None)
    out = tmp_path / "job"
    out.mkdir()
    (out / "note.json").write_text("{}")
    persist_job_end(out)
    from models.db.hashing import hash_local_file

    with get_session() as session:
        assert get_file_by_kind_sha256(
            session, "report", hash_local_file(out / "note.json").sha256
        )


def test_catalog_job_artifacts_disabled(tmp_path: Path):
    out = tmp_path / "off"
    out.mkdir()
    (out / "x.json").write_text("{}")
    assert catalog_job_artifacts(out) == []


def test_job_cli_list_get_and_errors(tmp_path: Path, catalog_db: Path, capsys):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    payload = _optimize_base(tmp_path, weights)
    path = tmp_path / "opt.yml"
    path.write_text(yaml.safe_dump(payload))
    config = load_optimize_config(path)
    handle = persist_job_start(config, stage="optimize")
    persist_job_end(config.experiment.output_dir, handle=handle, summary={})
    assert job_cli_main(["list"]) == 0
    listed = capsys.readouterr().out
    with get_session() as session:
        run_id = str(list_job_runs(session)[0].id)
    assert run_id in listed
    assert job_cli_main(["get", "--id", run_id, "--json"]) == 0
    payload_out = yaml.safe_load(capsys.readouterr().out)
    assert payload_out["id"] == run_id
    assert job_cli_main(["list", "--json"]) == 0
    assert job_cli_main(["list", "--stage", "nope"]) == 1
    assert job_cli_main(["get"]) == 2
    from uuid import uuid4

    assert job_cli_main(["get", "--id", str(uuid4())]) == 1


def test_job_cli_disabled(monkeypatch, capsys):
    monkeypatch.setenv("DATABASE_ENABLED", "false")
    assert job_cli_main(["list"]) == 1
    assert "unavailable" in capsys.readouterr().err


def test_optimize_pipeline_hashes_after_failure(
    tmp_path: Path, catalog_db: Path, mlflow_env: Path
):
    from tests.models.conftest import register_local_checkpoint

    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    model_uri = register_local_checkpoint("job_fail", weights)
    payload = _optimize_base(tmp_path, weights)
    payload["model"]["mlflow_model_uri"] = model_uri
    path = tmp_path / "opt.yml"
    path.write_text(yaml.safe_dump(payload))
    config = load_optimize_config(path)
    out = Path(config.experiment.output_dir)
    export_dir = out / "export"

    def fake_export(_config):
        export_dir.mkdir(parents=True, exist_ok=True)
        (export_dir / "model.onnx").write_bytes(b"onnx-fail")
        raise RuntimeError("export exploded")

    with (
        patch(
            "models.optimization.pipeline.export_classifier",
            side_effect=fake_export,
        ),
        patch(
            "models.optimization.tensorrt_utils.probe_tensorrt",
            return_value=type(
                "Status",
                (),
                {
                    "available": False,
                    "reason": "n/a",
                    "cuda_available": False,
                },
            )(),
        ),
        pytest.raises(RuntimeError, match="export exploded"),
    ):
        run_optimize(config)

    from models.db.hashing import hash_local_file

    with get_session() as session:
        assert get_file_by_kind_sha256(
            session,
            "export",
            hash_local_file(export_dir / "model.onnx").sha256,
        )
        runs = list_job_runs(session, stage="optimize", status="failed")
    assert runs
    assert "export exploded" in (runs[0].error or "")
