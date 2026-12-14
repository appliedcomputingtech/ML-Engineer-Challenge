"""Tests for prediction repository, worker helper, and API."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from models.db.catalog_models import register_trained_model
from models.db.predictions import log_prediction
from models.db.repositories.datasets import DatasetNotFoundError, create_dataset
from models.db.repositories.models import retire_model
from models.db.repositories.predictions import (
    PredictionNotFoundError,
    get_prediction_by_id,
    insert_prediction,
    insert_predictions,
    list_predictions,
)
from models.db.session import get_session, init_db, reset_engine
from models.db.settings import load_database_settings
from models.db.tables.datasets import DatasetCreate
from models.db.tables.predictions import PredictionCreate


def _write_ckpt(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"ckpt")
    return path


def _register(catalog_db: Path, name: str = "pred_model") -> object:
    return register_trained_model(
        name=name,
        model_type="classification",
        artifact_uri=str(_write_ckpt(catalog_db / f"{name}.pt")),
        architecture="efficientnet",
        variant="efficientnet_b0",
    )


def test_insert_prediction_denormalizes_model(catalog_db: Path) -> None:
    model = _register(catalog_db)
    assert model is not None
    with get_session() as session:
        row, created = insert_prediction(
            session,
            PredictionCreate(
                model_id=model.id,
                request_id="req-1",
                prediction={"label": 3, "scores": [0.1, 0.2, 0.7]},
                confidence=0.7,
                latency_ms=12.5,
                source="api",
            ),
        )
        assert created is True
        assert row.model_name == "pred_model"
        assert row.artifact_uri == model.artifact_uri
        assert row.prediction == {"label": 3, "scores": [0.1, 0.2, 0.7]}
        assert row.confidence == 0.7


def test_idempotency_key_is_scoped_to_model(catalog_db: Path) -> None:
    first_model = _register(catalog_db, name="idem_a")
    second_model = _register(catalog_db, name="idem_b")
    assert first_model is not None and second_model is not None
    with get_session() as session:
        first, created1 = insert_prediction(
            session,
            PredictionCreate(
                model_id=first_model.id,
                idempotency_key="shared-key",
                prediction={"label": 1},
            ),
        )
        second, created2 = insert_prediction(
            session,
            PredictionCreate(
                model_id=second_model.id,
                idempotency_key="shared-key",
                prediction={"label": 2},
            ),
        )
        first_id = first.id
        second_id = second.id
        second_pred = second.prediction
    assert created1 is True
    assert created2 is True
    assert first_id != second_id
    assert second_pred == {"label": 2}


def test_idempotency_key_requires_model_id(catalog_db: Path) -> None:
    with get_session() as session:
        with pytest.raises(ValueError, match="model_id"):
            insert_prediction(
                session,
                PredictionCreate(
                    idempotency_key="orphan-key",
                    prediction={"label": 0},
                ),
            )


def test_idempotency_key_returns_same_row(catalog_db: Path) -> None:
    model = _register(catalog_db, name="idem")
    assert model is not None
    payload = PredictionCreate(
        model_id=model.id,
        idempotency_key="job-42-item-7",
        prediction={"label": 1},
        source="batch",
    )
    with get_session() as session:
        first, created1 = insert_prediction(session, payload)
        second, created2 = insert_prediction(session, payload)
    assert created1 is True
    assert created2 is False
    assert first.id == second.id


def test_request_id_model_id_idempotent(catalog_db: Path) -> None:
    model = _register(catalog_db, name="req_idem")
    assert model is not None
    with get_session() as session:
        first, _ = insert_prediction(
            session,
            PredictionCreate(
                model_id=model.id,
                request_id="gateway-abc",
                prediction={"label": 0},
            ),
        )
        second, created = insert_prediction(
            session,
            PredictionCreate(
                model_id=model.id,
                request_id="gateway-abc",
                prediction={"label": 99},
            ),
        )
    assert created is False
    assert first.id == second.id
    assert second.prediction == {"label": 0}


def test_retired_model_id_still_logs(catalog_db: Path) -> None:
    model = _register(catalog_db, name="retired_ok")
    assert model is not None
    with get_session() as session:
        retire_model(session, model.id)
        row, created = insert_prediction(
            session,
            PredictionCreate(
                model_id=model.id,
                prediction={"label": 2},
                source="offline",
            ),
        )
    assert created is True
    assert row.model_name == "retired_ok"


def test_missing_model_id_raises(catalog_db: Path) -> None:
    from models.db.repositories.models import ModelNotFoundError

    with get_session() as session:
        with pytest.raises(ModelNotFoundError):
            insert_prediction(
                session,
                PredictionCreate(model_id=uuid4(), prediction={"label": 0}),
            )


def test_missing_dataset_id_raises(catalog_db: Path) -> None:
    model = _register(catalog_db, name="ds_missing")
    assert model is not None
    with get_session() as session:
        with pytest.raises(DatasetNotFoundError):
            insert_prediction(
                session,
                PredictionCreate(
                    model_id=model.id,
                    dataset_id=uuid4(),
                    prediction={"label": 0},
                ),
            )


def test_insert_prediction_accepts_dataset_id(catalog_db: Path) -> None:
    model = _register(catalog_db, name="ds_ok")
    assert model is not None
    root = catalog_db / "pred_ds"
    root.mkdir()
    with get_session() as session:
        dataset = create_dataset(
            session,
            DatasetCreate(
                slug="pred_ds",
                display_name="Pred DS",
                format="image_folder",
                root_uri=str(root),
            ),
        )
        dataset_id = dataset.id
        row, created = insert_prediction(
            session,
            PredictionCreate(
                model_id=model.id,
                dataset_id=dataset_id,
                prediction={"label": 1},
            ),
        )
    assert created is True
    assert row.dataset_id == dataset_id


def test_batch_rolls_back_on_later_failure(catalog_db: Path) -> None:
    from models.db.repositories.models import ModelNotFoundError

    model = _register(catalog_db, name="batch_atomic")
    assert model is not None
    with get_session() as session:
        with pytest.raises(ModelNotFoundError):
            insert_predictions(
                session,
                [
                    PredictionCreate(
                        model_id=model.id,
                        request_id="atomic-ok",
                        prediction={"label": 0},
                    ),
                    PredictionCreate(
                        model_id=uuid4(),
                        request_id="atomic-bad",
                        prediction={"label": 1},
                    ),
                ],
            )
        remaining = list_predictions(session, model_id=model.id, limit=10)
        assert remaining == []


def test_list_and_get_prediction(catalog_db: Path) -> None:
    model = _register(catalog_db, name="list_me")
    assert model is not None
    with get_session() as session:
        a, _ = insert_prediction(
            session,
            PredictionCreate(
                model_id=model.id,
                request_id="r1",
                prediction={"label": 1},
            ),
        )
        insert_prediction(
            session,
            PredictionCreate(
                model_id=model.id,
                request_id="r2",
                prediction={"label": 2},
                source="batch",
            ),
        )
        rows = list_predictions(session, model_id=model.id, limit=10)
        assert len(rows) == 2
        batch_only = list_predictions(session, source="batch")
        assert len(batch_only) == 1
        fetched = get_prediction_by_id(session, a.id)
        assert fetched.id == a.id
        with pytest.raises(PredictionNotFoundError):
            get_prediction_by_id(session, uuid4())


def test_worker_log_prediction(catalog_db: Path) -> None:
    model = _register(catalog_db, name="worker")
    assert model is not None
    row, created = log_prediction(
        PredictionCreate(
            model_id=model.id,
            idempotency_key="worker-key-1",
            prediction={"boxes": []},
            source="offline",
        )
    )
    assert created is True
    assert row.model_name == "worker"


@pytest.fixture
def api_client(catalog_db: Path) -> TestClient:
    from api.main import app

    reset_engine()
    init_db(load_database_settings())
    with TestClient(app, headers={"X-API-Key": "test-api-key"}) as client:
        yield client
    reset_engine()


def test_api_create_idempotent_and_list(
    api_client: TestClient, catalog_db: Path
) -> None:
    model = _register(catalog_db, name="api_pred")
    assert model is not None
    body = {
        "model_id": str(model.id),
        "idempotency_key": "api-key-9",
        "prediction": {"label": 5},
        "confidence": 0.91,
        "latency_ms": 8.0,
        "source": "api",
    }
    created = api_client.post("/predictions", json=body)
    assert created.status_code == 201
    data = created.json()
    assert data["model_name"] == "api_pred"
    assert data["prediction"] == {"label": 5}

    replay = api_client.post("/predictions", json=body)
    assert replay.status_code == 200
    assert replay.json()["id"] == data["id"]

    listed = api_client.get(f"/predictions?model_id={model.id}")
    assert listed.status_code == 200
    assert len(listed.json()) == 1

    got = api_client.get(f"/predictions/{data['id']}")
    assert got.status_code == 200
    assert got.json()["idempotency_key"] == "api-key-9"


def test_api_batch_and_not_found(api_client: TestClient, catalog_db: Path) -> None:
    model = _register(catalog_db, name="batch_pred")
    assert model is not None
    resp = api_client.post(
        "/predictions/batch",
        json={
            "items": [
                {
                    "model_id": str(model.id),
                    "request_id": "b1",
                    "prediction": {"label": 0},
                    "source": "batch",
                },
                {
                    "model_id": str(model.id),
                    "request_id": "b2",
                    "prediction": {"label": 1},
                    "source": "batch",
                },
            ]
        },
    )
    assert resp.status_code == 201
    assert len(resp.json()) == 2

    missing = api_client.get(f"/predictions/{uuid4()}")
    assert missing.status_code == 404

    bad_model = api_client.post(
        "/predictions",
        json={"model_id": str(uuid4()), "prediction": {"label": 0}},
    )
    assert bad_model.status_code == 404

    bad_dataset = api_client.post(
        "/predictions",
        json={
            "model_id": str(model.id),
            "dataset_id": str(uuid4()),
            "prediction": {"label": 0},
        },
    )
    assert bad_dataset.status_code == 404

    partial = api_client.post(
        "/predictions/batch",
        json={
            "items": [
                {
                    "model_id": str(model.id),
                    "request_id": "partial-ok",
                    "prediction": {"label": 0},
                },
                {
                    "model_id": str(uuid4()),
                    "request_id": "partial-bad",
                    "prediction": {"label": 1},
                },
            ]
        },
    )
    assert partial.status_code == 404
    listed = api_client.get(f"/predictions?model_id={model.id}")
    assert listed.status_code == 200
    assert len(listed.json()) == 2  # only the successful batch above


def test_api_rejects_bad_source(api_client: TestClient, catalog_db: Path) -> None:
    model = _register(catalog_db, name="bad_src")
    assert model is not None
    resp = api_client.post(
        "/predictions",
        json={
            "model_id": str(model.id),
            "prediction": {"label": 0},
            "source": "webhook",
        },
    )
    assert resp.status_code == 422
