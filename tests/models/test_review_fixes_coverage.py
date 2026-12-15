"""Coverage for review-fix paths: auth, catalog errors, CLI, migrations."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError

from models.dataset_cli import main as dataset_cli_main
from models.db.catalog_models import register_trained_model
from models.db.migrations import apply_catalog_migrations
from models.db.predictions import log_prediction, log_predictions
from models.db.repositories import predictions as predictions_repo
from models.db.repositories.predictions import insert_prediction, insert_predictions
from models.db.session import get_engine, get_session, init_db, reset_engine
from models.db.settings import load_database_settings
from models.db.tables.predictions import PredictionCreate
from models.db.uris import (
    assert_allowed_dataset_root,
    default_datasets_root,
    normalize_uri,
)
from models.model_cli import main as model_cli_main
from models.training.config import DetectDataConfig, DetectTrainConfig
from models.training.yolo_trainer import train_yolo
from models.validation.config import (
    ClassifyValidateConfig,
    ValidateModelConfig,
    _has_pinned_model_identity,
    load_validate_config,
)


def _ckpt(path: Path) -> Path:
    path.write_bytes(b"ckpt")
    return path


@pytest.fixture
def api_client(catalog_db: Path) -> TestClient:
    from api.main import app

    reset_engine()
    init_db(load_database_settings())
    with TestClient(app, headers={"X-API-Key": "test-api-key"}) as client:
        yield client
    reset_engine()


def test_api_model_and_dataset_error_paths(
    api_client: TestClient, catalog_db: Path
) -> None:
    missing_ds = api_client.get(f"/datasets/{uuid4()}")
    assert missing_ds.status_code == 404

    bad_status = api_client.get("/models", params={"status": "nope"})
    assert bad_status.status_code == 422

    missing_model = api_client.get(f"/models/{uuid4()}")
    assert missing_model.status_code == 404

    alias_missing = api_client.post(
        f"/models/{uuid4()}/alias",
        json={"alias": "production_ready"},
    )
    assert alias_missing.status_code == 404

    row = register_trained_model(
        name="cov_model",
        model_type="classification",
        artifact_uri=str(_ckpt(catalog_db / "cov.pt")),
    )
    assert row is not None
    bad_alias = api_client.post(
        f"/models/{row.id}/alias",
        json={"alias": "not-an-alias"},
    )
    assert bad_alias.status_code == 422

    retire_missing = api_client.post(f"/models/{uuid4()}/retire")
    assert retire_missing.status_code == 404


def test_api_prediction_error_and_replay_paths(
    api_client: TestClient, catalog_db: Path
) -> None:
    row = register_trained_model(
        name="cov_pred",
        model_type="classification",
        artifact_uri=str(_ckpt(catalog_db / "pred.pt")),
    )
    assert row is not None
    empty = api_client.post("/predictions/batch", json={"items": []})
    assert empty.status_code == 422

    bad_source = api_client.post(
        "/predictions/batch",
        json={
            "items": [
                {
                    "model_id": str(row.id),
                    "prediction": {"label": 0},
                    "source": "webhook",
                }
            ]
        },
    )
    assert bad_source.status_code == 422

    listed_bad = api_client.get("/predictions", params={"source": "webhook"})
    assert listed_bad.status_code == 422

    body = {
        "items": [
            {
                "model_id": str(row.id),
                "idempotency_key": "batch-replay",
                "prediction": {"label": 1},
            }
        ]
    }
    first = api_client.post("/predictions/batch", json=body)
    assert first.status_code == 201
    replay = api_client.post("/predictions/batch", json=body)
    assert replay.status_code == 200
    assert replay.json()[0]["id"] == first.json()[0]["id"]


def test_catalog_migrations_rewrite_old_idempotency_index(catalog_db: Path) -> None:
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text("DROP INDEX IF EXISTS uq_predictions_model_idempotency_key"))
        conn.execute(
            text(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_predictions_idempotency_key "
                "ON predictions (idempotency_key) "
                "WHERE idempotency_key IS NOT NULL"
            )
        )
    apply_catalog_migrations(engine)
    names = {idx["name"] for idx in inspect(engine).get_indexes("predictions")}
    assert "uq_predictions_model_idempotency_key" in names
    assert "uq_predictions_idempotency_key" not in names

    from sqlalchemy import create_engine

    apply_catalog_migrations(create_engine("sqlite://"))


def test_dataset_root_policy(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("DATASETS_ALLOW_ANY_ROOT", raising=False)
    monkeypatch.setenv("DATASETS_ROOT", str(tmp_path / "allowed"))
    (tmp_path / "allowed").mkdir()
    assert default_datasets_root() == (tmp_path / "allowed").resolve()
    assert_allowed_dataset_root("s3://bucket/data")
    inside = tmp_path / "allowed" / "cifar"
    inside.mkdir()
    assert_allowed_dataset_root(str(inside))
    with pytest.raises(ValueError, match="DATASETS_ROOT"):
        assert_allowed_dataset_root(str(tmp_path / "outside"))

    monkeypatch.delenv("DATASETS_ROOT", raising=False)
    assert default_datasets_root().name == "datasets"


def test_register_trained_model_rejects_bad_dataset_id(catalog_db: Path) -> None:
    with pytest.raises(ValueError, match="Invalid dataset_id"):
        register_trained_model(
            name="bad_ds",
            model_type="classification",
            artifact_uri=str(_ckpt(catalog_db / "bad.pt")),
            dataset_id="not-a-uuid",
        )


def test_worker_prediction_helpers(
    catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = register_trained_model(
        name="worker_cov",
        model_type="classification",
        artifact_uri=str(_ckpt(catalog_db / "worker.pt")),
    )
    assert row is not None
    logged = log_predictions(
        [
            PredictionCreate(
                model_id=row.id,
                request_id="w1",
                prediction={"label": 0},
                source="offline",
            )
        ]
    )
    assert logged[0][1] is True

    monkeypatch.setenv("DATABASE_ENABLED", "false")
    with pytest.raises(RuntimeError, match="database.enabled"):
        log_prediction(PredictionCreate(model_id=row.id, prediction={"label": 0}))
    with pytest.raises(RuntimeError, match="database.enabled"):
        log_predictions([])


def test_insert_prediction_integrity_recovery(
    catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = register_trained_model(
        name="race",
        model_type="classification",
        artifact_uri=str(_ckpt(catalog_db / "race.pt")),
    )
    assert row is not None
    payload = PredictionCreate(
        model_id=row.id,
        idempotency_key="race-key",
        prediction={"label": 3},
    )
    with get_session() as session:
        first, _ = insert_prediction(session, payload)
        first_id = first.id
        finds = {"n": 0}
        real_find = predictions_repo._find_idempotent

        def fake_find(sess, item):
            finds["n"] += 1
            if finds["n"] == 1:
                return None
            return real_find(sess, item)

        monkeypatch.setattr(predictions_repo, "_find_idempotent", fake_find)

        def boom(*_args, **_kwargs):
            raise IntegrityError("stmt", {}, Exception("dup"))

        monkeypatch.setattr(session, "commit", boom)
        recovered, created = insert_prediction(session, payload)
        assert created is False
        assert recovered.id == first_id


def test_insert_predictions_integrity_recovery(
    catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = register_trained_model(
        name="batch_race",
        model_type="classification",
        artifact_uri=str(_ckpt(catalog_db / "batch_race.pt")),
    )
    assert row is not None
    payload = PredictionCreate(
        model_id=row.id,
        idempotency_key="batch-race",
        prediction={"label": 4},
    )
    with get_session() as session:
        insert_prediction(session, payload)
        finds = {"n": 0}
        real_find = predictions_repo._find_idempotent

        def fake_find(sess, item):
            finds["n"] += 1
            if finds["n"] == 1:
                return None
            return real_find(sess, item)

        monkeypatch.setattr(predictions_repo, "_find_idempotent", fake_find)
        calls = {"n": 0}
        real_commit = session.commit

        def flaky_commit():
            calls["n"] += 1
            if calls["n"] == 1:
                raise IntegrityError("stmt", {}, Exception("dup"))
            return real_commit()

        monkeypatch.setattr(session, "commit", flaky_commit)
        results = insert_predictions(session, [payload])
        assert results[0][1] is False


def test_yolo_trainer_rejects_reserved_kwargs(tmp_path: Path) -> None:
    config = DetectTrainConfig(
        data=DetectDataConfig(
            dataset_id=str(uuid4()),
            yolo_data_yaml=str(tmp_path / "data.yaml"),
        )
    )
    config.train.yolo_kwargs = {"data": "other.yaml"}
    with pytest.raises(ValueError, match="yolo_kwargs"):
        train_yolo(config)


def test_validate_identity_helpers(tmp_path: Path, catalog_db: Path) -> None:
    assert _has_pinned_model_identity(
        ValidateModelConfig(
            architecture="resnet",
            variant="resnet18",
            mlflow_model_uri="catalog:demo/production_ready",
        )
    )
    assert not _has_pinned_model_identity(
        ValidateModelConfig(
            architecture="resnet",
            variant="resnet18",
            mlflow_model_uri="not-a-uri",
        )
    )
    assert _has_pinned_model_identity(
        ValidateModelConfig(
            architecture="resnet",
            variant="resnet18",
            mlflow_model_uri="models:/demo/challenger",
        )
    )

    from PIL import Image

    data_root = tmp_path / "images"
    (data_root / "a").mkdir(parents=True)
    Image.new("RGB", (16, 16), color=(1, 2, 3)).save(data_root / "a" / "0.png")
    from tests.models.conftest import register_folder_dataset

    dataset_id = register_folder_dataset(data_root, "review_folder")
    cfg = tmp_path / "val.yml"
    cfg.write_text(
        "experiment: {name: v, output_dir: " + str(tmp_path / "o") + "}\n"
        "model:\n"
        "  architecture: efficientnet\n"
        "  variant: efficientnet_b0\n"
        "  num_classes: 2\n"
        "  mlflow_model_uri: catalog:demo/production_ready\n"
        "eval:\n"
        "  dataset:\n"
        f"    dataset_id: {dataset_id}\n"
        "    split: val\n"
        "  transforms:\n"
        "    name: imagenet_classify\n"
        "    version: '1'\n"
        "promote_production_ready: true\n"
    )
    loaded = load_validate_config(cfg)
    assert isinstance(loaded, ClassifyValidateConfig)


def test_dataset_and_model_cli_text_and_errors(
    catalog_db: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = catalog_db / "cli_text"
    root.mkdir()
    assert (
        dataset_cli_main(
            [
                "register",
                "--slug",
                "cli_text",
                "--format",
                "image_folder",
                "--root",
                str(root),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        dataset_cli_main(
            [
                "register",
                "--slug",
                "cli_text",
                "--format",
                "image_folder",
                "--root",
                str(root),
            ]
        )
        == 0
    )
    assert dataset_cli_main(["list"]) == 0
    assert dataset_cli_main(["get", "--slug", "cli_text"]) == 0
    assert dataset_cli_main(["get"]) == 2
    assert dataset_cli_main(["get", "--slug", "missing"]) == 1
    from tests.models.conftest import ensure_default_dataset_roots

    ensure_default_dataset_roots(Path.cwd())
    assert dataset_cli_main(["seed"]) == 0

    model = register_trained_model(
        name="cli_model",
        model_type="classification",
        artifact_uri=str(_ckpt(catalog_db / "cli.pt")),
    )
    assert model is not None
    assert model_cli_main(["list"]) == 0
    capsys.readouterr()
    assert model_cli_main(["get", "--id", str(model.id)]) == 0
    assert model_cli_main(["get"]) == 2
    assert model_cli_main(["get", "--id", str(uuid4())]) == 1
    assert model_cli_main(["promote", "--id", str(model.id)]) == 0
    assert model_cli_main(["promote", "--id", str(uuid4())]) == 1
    assert model_cli_main(["retire", "--id", str(model.id)]) == 0
    assert model_cli_main(["retire", "--id", str(uuid4())]) == 1
    assert model_cli_main(["list"]) == 0


def test_cli_disabled_model_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATABASE_ENABLED", "false")
    assert model_cli_main(["list"]) == 1


def test_normalize_relative_file_uri(tmp_path: Path) -> None:
    target = tmp_path / "rel.pt"
    target.write_bytes(b"x")
    got = normalize_uri("file://rel.pt", base=tmp_path)
    assert Path(got).name == "rel.pt"
