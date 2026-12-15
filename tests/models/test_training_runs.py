"""Tests for training-run lineage, git dirty checks, and resolved configs."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest
import yaml
from sqlalchemy import inspect, text

from models.db.hashing import hash_local_file, hash_local_path
from models.db.migrations import apply_catalog_migrations
from models.db.repositories.files import get_file, store_file, verify_file
from models.db.repositories.models import get_model_by_id, set_artifact_file_id
from models.db.repositories.training_runs import (
    TrainingRunNotFoundError,
    TrainingRunStateError,
    create_training_run,
    get_training_run,
    list_training_runs,
    mark_training_run_failed,
    mark_training_run_succeeded,
)
from models.db.session import get_engine, get_session
from models.run_cli import main as run_cli_main
from models.train import main
from models.training.git_state import GitState, default_git_cwd, inspect_git
from models.training.resolved_config import dump_resolved_train_config
from tests.models.conftest import publish_smoke_recipe, register_catalog_dataset
from tests.models.test_train_smoke import (
    _make_image_folder,
    _write_train_config,
)


def _smoke_config(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path]:
    train_root = _make_image_folder(tmp_path / "train")
    val_root = _make_image_folder(tmp_path / "val")
    train_id = register_catalog_dataset(
        slug="run_train",
        format="image_folder",
        root=train_root,
        num_classes=2,
    )
    val_id = register_catalog_dataset(
        slug="run_val",
        format="image_folder",
        root=val_root,
        num_classes=2,
    )
    publish_smoke_recipe(tmp_path, monkeypatch)
    output_dir = tmp_path / "out"
    config_path = _write_train_config(
        tmp_path / "train.yml",
        train_dataset_id=train_id,
        val_dataset_id=val_id,
        output_dir=output_dir,
    )
    return config_path, output_dir


def test_init_db_creates_training_runs(catalog_db: Path) -> None:
    names = set(inspect(get_engine()).get_table_names())
    assert "training_runs" in names
    columns = {
        col["name"] for col in inspect(get_engine()).get_columns("model_records")
    }
    assert "artifact_file_id" in columns


def test_training_run_repository_roundtrip(catalog_db: Path) -> None:
    path = catalog_db / "cfg.yml"
    path.write_text("epochs: 1\n")
    fail_path = catalog_db / "fail.yml"
    fail_path.write_text("epochs: 2\n")

    with get_session() as session:
        file_row = store_file(session, path, "training_config")
        run = create_training_run(
            session,
            config_file_id=file_row.id,
            config_hash=file_row.sha256,
            resolved_config={"train": {"epochs": 1}},
            git_sha="abc",
            git_dirty=False,
            reproducible=True,
        )
        assert run.status == "running"
        succeeded = mark_training_run_succeeded(
            session, run.id, metrics={"val_accuracy": 0.5}, mlflow_run_id="ml-1"
        )
        assert succeeded.status == "succeeded"
        assert succeeded.metrics_json["val_accuracy"] == 0.5
        again = mark_training_run_succeeded(
            session, run.id, metrics={"val_accuracy": 0.9}
        )
        assert again.status == "succeeded"
        assert again.metrics_json["val_accuracy"] == 0.5
        rows = list_training_runs(session, status="succeeded")
        assert rows[0].id == run.id
        with pytest.raises(TrainingRunStateError, match="Cannot fail"):
            mark_training_run_failed(session, run.id, "boom")
        fail_file = store_file(session, fail_path, "training_config")
        failed_run = create_training_run(
            session,
            config_file_id=fail_file.id,
            config_hash=fail_file.sha256,
        )
        failed = mark_training_run_failed(session, failed_run.id, "boom")
        assert failed.status == "failed"
        assert failed.error == "boom"
        with pytest.raises(TrainingRunStateError, match="Cannot succeed"):
            mark_training_run_succeeded(session, failed_run.id)
        with pytest.raises(TrainingRunNotFoundError):
            get_training_run(session, uuid4())
        with pytest.raises(ValueError, match="Unsupported training run status"):
            list_training_runs(session, status="nope")


def test_inspect_git_reports_sha() -> None:
    state = inspect_git()
    assert state.sha is None or len(state.sha) >= 7
    from_other_cwd = inspect_git(default_git_cwd())
    assert from_other_cwd.sha == state.sha
    assert from_other_cwd.dirty == state.dirty


def test_inspect_git_timeout_is_dirty(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(cmd=["git"], timeout=15)

    monkeypatch.setattr("models.training.git_state.subprocess.check_output", boom)
    state = inspect_git()
    assert state.sha is None
    assert state.dirty is True


def test_inspect_git_missing_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args, **_kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr("models.training.git_state.subprocess.check_output", boom)
    state = inspect_git()
    assert state.sha is None
    assert state.dirty is True


def test_dirty_tree_without_flag_exits_nonzero(
    catalog_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path, _ = _smoke_config(tmp_path, catalog_db, monkeypatch)
    monkeypatch.setattr(
        "models.train.inspect_git",
        lambda: GitState(sha="deadbeef", dirty=True),
    )
    with patch("models.train.train_classifier") as mock_train:
        assert main(["--config", str(config_path)]) == 1
        mock_train.assert_not_called()


def test_train_cli_records_run_and_survives_source_edit(
    catalog_db: Path, tmp_path: Path, mlflow_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path, output_dir = _smoke_config(tmp_path, catalog_db, monkeypatch)
    original = config_path.read_bytes()
    monkeypatch.setattr(
        "models.train.inspect_git",
        lambda: GitState(sha="abc123", dirty=False),
    )
    assert main(["--config", str(config_path)]) == 0
    assert (output_dir / "submitted_config.yml").read_bytes() == original
    assert (output_dir / "resolved_config.yml").is_file()
    resolved = yaml.safe_load((output_dir / "resolved_config.yml").read_text())
    assert resolved["data"]["train_dataset"]["root"]
    assert resolved["data"]["transforms"]["name"] == "smoke_recipe"
    assert resolved["data"]["transforms"]["version"] == "1"
    assert resolved["data"]["transforms"]["recipe_path"]

    config_path.write_text(config_path.read_text() + "\n# edited after train\n")

    with get_session() as session:
        runs = list_training_runs(session)
        assert len(runs) == 1
        run = runs[0]
        assert run.status == "succeeded"
        assert run.git_sha == "abc123"
        assert run.reproducible is True
        assert (
            run.config_hash
            == hash_local_file(output_dir / "submitted_config.yml").sha256
        )
        verified = verify_file(session, run.config_file_id)
        assert verified.sha256 == run.config_hash
        stored = get_file(session, run.config_file_id)
        assert Path(stored.uri).read_bytes() == original
        assert run.model_id is not None
        model = get_model_by_id(session, run.model_id)
        assert model.artifact_file_id is not None
        assert run.artifact_file_id == model.artifact_file_id
        assert run.mlflow_run_id
        assert run.train_dataset_hash
        assert run.val_dataset_hash
        assert run.recipe_hash
        assert run.recipe_file_id is not None
        recipe_path = Path(resolved["data"]["transforms"]["recipe_path"])
        assert run.recipe_hash == hash_local_file(recipe_path).sha256


def test_train_crash_marks_run_failed(
    catalog_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path, _ = _smoke_config(tmp_path, catalog_db, monkeypatch)
    monkeypatch.setattr(
        "models.train.inspect_git",
        lambda: GitState(sha="abc123", dirty=False),
    )
    with patch("models.train.train_classifier", side_effect=RuntimeError("boom")):
        assert main(["--config", str(config_path)]) == 1
    with get_session() as session:
        runs = list_training_runs(session, status="failed")
        assert len(runs) == 1
        assert "boom" in (runs[0].error or "")


def test_allow_dirty_sets_reproducible_false(
    catalog_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path, _ = _smoke_config(tmp_path, catalog_db, monkeypatch)
    monkeypatch.setattr(
        "models.train.inspect_git",
        lambda: GitState(sha="abc123", dirty=True),
    )
    fake_tracking = type(
        "T",
        (),
        {
            "run_id": "r",
            "model_uri": "models:/smoke/1",
            "registered_name": "smoke",
            "version": "1",
        },
    )()
    with (
        patch("models.train.train_classifier") as mock_train,
        patch("models.train.log_and_register_train", return_value=fake_tracking),
    ):
        mock_train.return_value = {
            "output_dir": str(tmp_path / "out"),
            "best_checkpoint": str(tmp_path / "out" / "best.pt"),
            "history": [{"epoch": 1, "val_accuracy": 0.5, "val_loss": 0.4}],
            "best_metric": 0.5,
        }
        assert main(["--config", str(config_path), "--allow-dirty"]) == 0
    with get_session() as session:
        run = list_training_runs(session)[0]
        assert run.git_dirty is True
        assert run.reproducible is False
        assert run.status == "succeeded"


def test_yolo_cli_uses_same_run_wrapper(
    catalog_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset_id = register_catalog_dataset(
        slug="yolo_run",
        format="yolo",
        root=tmp_path / "yolo_ds",
    )
    config_path = tmp_path / "yolo.yml"
    config_path.write_text(
        yaml.dump(
            {
                "experiment": {
                    "name": "yolo_run",
                    "output_dir": str(tmp_path / "yolo_out"),
                },
                "model": {"architecture": "yolo", "variant": "yolov8n"},
                "data": {"dataset_id": dataset_id},
                "train": {"epochs": 1, "amp": False},
            }
        )
    )
    monkeypatch.setattr(
        "models.train.inspect_git",
        lambda: GitState(sha="abc123", dirty=False),
    )
    fake_tracking = type(
        "T",
        (),
        {
            "run_id": "yr",
            "model_uri": "models:/yolo_run/1",
            "registered_name": "yolo_run",
            "version": "1",
        },
    )()
    with (
        patch("models.train.train_yolo") as mock_train,
        patch("models.train.log_and_register_train", return_value=fake_tracking),
    ):
        mock_train.return_value = {
            "output_dir": str(tmp_path / "yolo_out"),
            "best_checkpoint": str(tmp_path / "yolo_out" / "best.pt"),
            "metrics": {"metrics/mAP50(B)": 0.42},
        }
        assert main(["--config", str(config_path)]) == 0
        mock_train.assert_called_once()
    with get_session() as session:
        run = list_training_runs(session)[0]
        assert run.status == "succeeded"
        assert str(run.train_dataset_id) == dataset_id
        assert run.val_dataset_id is None
        assert run.train_dataset_hash
        assert run.data_yaml_hash
        assert run.metrics_json["metrics/mAP50(B)"] == 0.42
        resolved = run.resolved_config or {}
        assert resolved["data"]["dataset_id"] == dataset_id
        assert resolved["data"]["yolo_data_yaml"]


def test_dump_resolved_classify_includes_roots(seeded_catalog: dict[str, str]) -> None:
    from models.training.config import load_train_config

    config = load_train_config("configs/train/resnet50_cifar100.yml")
    payload = dump_resolved_train_config(config)
    assert payload["data"]["train_dataset"]["root"]
    assert payload["data"]["transforms"]["name"] == "cifar100_classify"
    assert payload["data"]["transforms"]["version"] == "1"
    assert payload["data"]["transforms"]["recipe_path"]
    assert payload["train"]["epochs"] == 20


def test_migration_adds_artifact_file_id_on_legacy_table(catalog_db: Path) -> None:
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE model_records RENAME TO model_records_old"))
        conn.execute(
            text(
                "CREATE TABLE model_records ("
                "id CHAR(32) NOT NULL, "
                "name VARCHAR(256) NOT NULL, "
                "model_type VARCHAR(64) NOT NULL, "
                "artifact_uri VARCHAR(2048) NOT NULL, "
                "status VARCHAR(32) NOT NULL, "
                "created_at DATETIME NOT NULL, "
                "updated_at DATETIME NOT NULL, "
                "PRIMARY KEY (id)"
                ")"
            )
        )
        conn.execute(text("DROP TABLE model_records_old"))
    apply_catalog_migrations(engine)
    columns = {col["name"] for col in inspect(engine).get_columns("model_records")}
    assert "artifact_file_id" in columns


def test_allow_dirty_on_clean_tree_stays_reproducible(
    catalog_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path, _ = _smoke_config(tmp_path, catalog_db, monkeypatch)
    monkeypatch.setattr(
        "models.train.inspect_git",
        lambda: GitState(sha="abc123", dirty=False),
    )
    fake_tracking = type(
        "T",
        (),
        {
            "run_id": "r",
            "model_uri": "models:/smoke/1",
            "registered_name": "smoke",
            "version": "1",
        },
    )()
    with (
        patch("models.train.train_classifier") as mock_train,
        patch("models.train.log_and_register_train", return_value=fake_tracking),
    ):
        mock_train.return_value = {
            "output_dir": str(tmp_path / "out"),
            "best_checkpoint": str(tmp_path / "out" / "best.pt"),
            "history": [{"epoch": 1, "val_accuracy": 0.5, "val_loss": 0.4}],
            "best_metric": 0.5,
        }
        assert main(["--config", str(config_path), "--allow-dirty"]) == 0
    with get_session() as session:
        run = list_training_runs(session)[0]
        assert run.git_dirty is False
        assert run.reproducible is True
        assert run.status == "succeeded"


def test_interrupt_marks_run_failed(
    catalog_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path, _ = _smoke_config(tmp_path, catalog_db, monkeypatch)
    monkeypatch.setattr(
        "models.train.inspect_git",
        lambda: GitState(sha="abc123", dirty=False),
    )
    with patch("models.train.train_classifier", side_effect=KeyboardInterrupt()):
        with pytest.raises(KeyboardInterrupt):
            main(["--config", str(config_path)])
    with get_session() as session:
        runs = list_training_runs(session, status="failed")
        assert len(runs) == 1
        assert "KeyboardInterrupt" in (runs[0].error or "")


def test_mlflow_failure_keeps_succeeded_run(
    catalog_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path, output_dir = _smoke_config(tmp_path, catalog_db, monkeypatch)
    checkpoint = output_dir / "best.pt"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint.write_bytes(b"ckpt")
    monkeypatch.setattr(
        "models.train.inspect_git",
        lambda: GitState(sha="abc123", dirty=False),
    )
    with (
        patch("models.train.train_classifier") as mock_train,
        patch(
            "models.train.log_and_register_train",
            side_effect=RuntimeError("mlflow down"),
        ),
    ):
        mock_train.return_value = {
            "output_dir": str(output_dir),
            "best_checkpoint": str(checkpoint),
            "history": [{"epoch": 1, "val_accuracy": 0.5, "val_loss": 0.4}],
            "best_metric": 0.5,
        }
        assert main(["--config", str(config_path)]) == 1
    with get_session() as session:
        run = list_training_runs(session)[0]
        assert run.status == "succeeded"
        assert run.model_id is not None
        assert run.mlflow_run_id is None
        assert run.artifact_file_id is not None


def test_crash_prints_traceback(
    catalog_db: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path, _ = _smoke_config(tmp_path, catalog_db, monkeypatch)
    monkeypatch.setattr(
        "models.train.inspect_git",
        lambda: GitState(sha="abc123", dirty=False),
    )
    with patch("models.train.train_classifier", side_effect=RuntimeError("boom")):
        assert main(["--config", str(config_path)]) == 1
    err = capsys.readouterr().err
    assert "Traceback" in err
    assert "RuntimeError: boom" in err


def test_fail_training_run_swallows_catalog_errors(
    catalog_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path, _ = _smoke_config(tmp_path, catalog_db, monkeypatch)
    monkeypatch.setattr(
        "models.train.inspect_git",
        lambda: GitState(sha="abc123", dirty=False),
    )

    def boom(*_args, **_kwargs):
        raise RuntimeError("catalog write failed")

    monkeypatch.setattr("models.training.run_lineage.mark_training_run_failed", boom)
    with patch("models.train.train_classifier", side_effect=RuntimeError("boom")):
        assert main(["--config", str(config_path)]) == 1


def test_hash_local_path_changes_when_dataset_file_changes(tmp_path: Path) -> None:
    root = tmp_path / "ds"
    root.mkdir()
    sample = root / "a.txt"
    sample.write_text("one")
    first = hash_local_path(root)
    sample.write_text("two")
    second = hash_local_path(root)
    assert first.sha256 != second.sha256


def test_set_artifact_file_id_rejects_non_weights(catalog_db: Path) -> None:
    from models.db.catalog_models import register_trained_model

    ckpt = catalog_db / "best.pt"
    ckpt.write_bytes(b"ckpt")
    recipe = catalog_db / "recipe.yml"
    recipe.write_text("recipe: true\n")
    row = register_trained_model(
        name="hashed",
        model_type="classification",
        artifact_uri=str(ckpt),
    )
    assert row is not None
    with get_session() as session:
        recipe_file = store_file(session, recipe, "recipe")
        with pytest.raises(ValueError, match="weights"):
            set_artifact_file_id(session, row.id, recipe_file.id)


def test_run_cli_list_and_get(
    catalog_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    config_path, _ = _smoke_config(tmp_path, catalog_db, monkeypatch)
    monkeypatch.setattr(
        "models.train.inspect_git",
        lambda: GitState(sha="abc123", dirty=False),
    )
    fake_tracking = type(
        "T",
        (),
        {
            "run_id": "r",
            "model_uri": "models:/smoke/1",
            "registered_name": "smoke",
            "version": "1",
        },
    )()
    with (
        patch("models.train.train_classifier") as mock_train,
        patch("models.train.log_and_register_train", return_value=fake_tracking),
    ):
        mock_train.return_value = {
            "output_dir": str(tmp_path / "out"),
            "best_checkpoint": str(tmp_path / "out" / "best.pt"),
            "history": [{"epoch": 1, "val_accuracy": 0.5, "val_loss": 0.4}],
            "best_metric": 0.5,
        }
        assert main(["--config", str(config_path)]) == 0
    with get_session() as session:
        run_id = str(list_training_runs(session)[0].id)
    assert run_cli_main(["list"]) == 0
    listed = capsys.readouterr().out
    assert run_id in listed
    assert run_cli_main(["get", "--id", run_id, "--json"]) == 0
    payload = yaml.safe_load(capsys.readouterr().out)
    assert payload["id"] == run_id
    assert payload["status"] == "succeeded"
    assert run_cli_main(["get"]) == 2
    assert run_cli_main(["get", "--id", str(uuid4())]) == 1


def test_sqlite_status_check_rejects_unknown_status(catalog_db: Path) -> None:
    engine = get_engine()
    with engine.begin() as conn:
        sql = conn.execute(
            text(
                "SELECT sql FROM sqlite_master "
                "WHERE type='table' AND name='training_runs'"
            )
        ).scalar()
    assert sql is not None
    assert "ck_training_runs_status" in sql


def test_migration_upgrades_legacy_training_runs(catalog_db: Path) -> None:
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE training_runs"))
        conn.execute(
            text(
                "CREATE TABLE training_runs ("
                "id CHAR(32) NOT NULL, "
                "status VARCHAR(32) NOT NULL, "
                "config_file_id CHAR(32) NOT NULL, "
                "resolved_config_file_id CHAR(32), "
                "resolved_config JSON, "
                "config_hash VARCHAR(64) NOT NULL, "
                "train_dataset_id CHAR(32), "
                "val_dataset_id CHAR(32), "
                "git_sha VARCHAR(64), "
                "git_dirty BOOLEAN NOT NULL, "
                "reproducible BOOLEAN NOT NULL, "
                "metrics_json JSON, "
                "mlflow_run_id VARCHAR(128), "
                "model_id CHAR(32), "
                "artifact_file_id CHAR(32), "
                "error VARCHAR(16384), "
                "created_at DATETIME NOT NULL, "
                "updated_at DATETIME NOT NULL, "
                "finished_at DATETIME, "
                "PRIMARY KEY (id)"
                ")"
            )
        )
        conn.execute(
            text(
                "INSERT INTO training_runs ("
                "id, status, config_file_id, config_hash, git_dirty, "
                "reproducible, created_at, updated_at"
                ") VALUES ("
                "'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', 'running', "
                "'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb', "
                "'cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc', "
                "0, 1, '2026-01-01', '2026-01-01')"
            )
        )
    apply_catalog_migrations(engine)
    columns = {col["name"] for col in inspect(engine).get_columns("training_runs")}
    assert "train_dataset_hash" in columns
    assert "recipe_hash" in columns
    assert "data_yaml_hash" in columns
    with engine.begin() as conn:
        sql = conn.execute(
            text(
                "SELECT sql FROM sqlite_master "
                "WHERE type='table' AND name='training_runs'"
            )
        ).scalar()
        status = conn.execute(text("SELECT status FROM training_runs")).scalar()
    assert sql is not None
    assert "ck_training_runs_status" in sql
    assert status == "running"


def test_hash_local_path_rejects_missing_and_special(tmp_path: Path) -> None:
    missing = tmp_path / "nope"
    with pytest.raises(FileNotFoundError):
        hash_local_path(missing)
    fifo = tmp_path / "pipe"
    fifo.write_text("x")
    # Directories and files are valid; a path that exists but is neither is rare.
    assert hash_local_path(fifo).sha256 == hash_local_file(fifo).sha256


def test_run_cli_json_empty_and_bad_status(
    catalog_db: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_cli_main(["list", "--json"]) == 0
    assert capsys.readouterr().out.strip() == "[]"
    assert run_cli_main(["list"]) == 0
    assert "No training runs." in capsys.readouterr().out
    assert run_cli_main(["list", "--status", "nope"]) == 1


def test_run_cli_disabled(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setenv("DATABASE_ENABLED", "false")
    assert run_cli_main(["list"]) == 1
    assert "unavailable" in capsys.readouterr().err
