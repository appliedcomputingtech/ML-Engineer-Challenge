"""Tests for YOLO optimize export with mocked Ultralytics."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

from models.optimization.config import (
    DetectOptimizeConfig,
    load_optimize_config,
)
from models.optimization.pipeline import run_optimize
from models.optimization.tensorrt_utils import TensorRTStatus
from models.optimization.yolo_export import resolve_export_path


@pytest.fixture(autouse=True)
def _disable_optimize_mlflow_logging(monkeypatch):
    from models.mlflow_tracking.stage_runs import OptimizeTrackingResult

    monkeypatch.setattr(
        "models.optimization.pipeline.log_optimize_run",
        lambda *args, **kwargs: OptimizeTrackingResult(run_id="test-optimize-run"),
    )


def test_resolve_export_path_from_string(tmp_path: Path):
    onnx = tmp_path / "model.onnx"
    onnx.write_bytes(b"onnx")
    assert resolve_export_path(str(onnx), tmp_path, (".onnx",)) == onnx


def test_resolve_export_path_fallback_glob(tmp_path: Path):
    onnx = tmp_path / "weights.onnx"
    onnx.write_bytes(b"onnx")
    resolved = resolve_export_path("missing.onnx", tmp_path, (".onnx",))
    assert resolved == onnx


def test_resolve_export_path_excludes_int8_for_fp32(tmp_path: Path):
    fp32 = tmp_path / "yolov8n.onnx"
    int8 = tmp_path / "yolov8n_int8.onnx"
    fp32.write_bytes(b"fp32")
    int8.write_bytes(b"int8")
    # Lexicographic last would be int8; exclusions must prefer fp32.
    resolved = resolve_export_path(
        "missing.onnx",
        tmp_path,
        (".onnx",),
        name_excludes=("int8",),
    )
    assert resolved == fp32


def test_resolve_export_path_prefers_int8_when_requested(tmp_path: Path):
    fp32 = tmp_path / "yolov8n.onnx"
    int8 = tmp_path / "yolov8n_int8.onnx"
    fp32.write_bytes(b"fp32")
    int8.write_bytes(b"int8")
    resolved = resolve_export_path(
        "missing.onnx",
        [tmp_path],
        (".onnx",),
        name_includes="int8",
    )
    assert resolved == int8


def test_resolve_export_path_searches_multiple_dirs(tmp_path: Path):
    first = tmp_path / "a"
    second = tmp_path / "b"
    first.mkdir()
    second.mkdir()
    onnx = second / "weights.onnx"
    onnx.write_bytes(b"onnx")
    resolved = resolve_export_path(
        "missing.onnx",
        [first, second],
        (".onnx",),
    )
    assert resolved == onnx


def test_yolo_onnx_export_copies_and_skips_engines(
    tmp_path: Path, monkeypatch, mlflow_env: Path
):
    from tests.models.conftest import register_local_checkpoint

    monkeypatch.chdir(tmp_path)
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    model_uri = register_local_checkpoint("yolo_opt_export", weights)
    produced_onnx = tmp_path / "best.onnx"

    mock_model = MagicMock()

    def fake_export(**kwargs):
        produced_onnx.write_bytes(b"fake-onnx")
        return str(produced_onnx)

    mock_model.export.side_effect = fake_export

    cfg = {
        "experiment": {"name": "yolo_opt", "output_dir": str(tmp_path / "out")},
        "model": {
            "architecture": "yolo",
            "variant": "yolov8n",
            "weights_path": str(weights),
            "mlflow_model_uri": model_uri,
        },
        "export": {
            "formats": ["onnx", "engine_fp16"],
            "image_size": 640,
            "batch_size": 1,
        },
        "calibration": {},
    }
    config_path = tmp_path / "opt.yml"
    config_path.write_text(yaml.safe_dump(cfg))
    config = load_optimize_config(config_path)
    assert isinstance(config, DetectOptimizeConfig)

    unavailable = TensorRTStatus(
        available=False,
        reason="CUDA is not available",
        cuda_available=False,
    )
    with (
        patch("models.optimization.yolo_export.YoloModel", return_value=mock_model),
        patch(
            "models.optimization.tensorrt_utils.probe_tensorrt",
            return_value=unavailable,
        ),
        patch(
            "models.optimization.yolo_export.onnx_file_metrics",
            return_value={"size_mb": 0.1, "latency_ms_cpu": 4.2},
        ),
    ):
        summary = run_optimize(config)

    export_dir = Path(summary["export_dir"])
    assert (export_dir / "model.onnx").exists()
    assert (export_dir / "model.onnx").read_bytes() == b"fake-onnx"
    assert summary["artifacts"]["onnx_fp32"]
    assert "engine_fp16" in summary["skipped"]
    assert summary["metrics"]["files"]["model.onnx"]["latency_ms_cpu"] == 4.2
    mock_model.export.assert_called()


def test_yolo_int8_onnx_export_mocked(
    tmp_path: Path, monkeypatch, mlflow_env: Path, catalog_db: Path
):
    from tests.models.conftest import register_local_checkpoint, register_yolo_dataset

    monkeypatch.chdir(tmp_path)
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    model_uri = register_local_checkpoint("yolo_int8_export", weights)
    yolo_root = tmp_path / "yolo_ds"
    yolo_root.mkdir()
    data_yaml = yolo_root / "data.yaml"
    data_yaml.write_text("path: .\ntrain: images\nval: images\nnames: {0: a}\n")
    dataset_id = register_yolo_dataset(yolo_root, "yolo_int8")
    int8_onnx = tmp_path / "best_int8.onnx"

    mock_model = MagicMock()

    def fake_export(**kwargs):
        assert kwargs.get("int8") is True
        assert kwargs.get("data") == str(data_yaml.resolve())
        int8_onnx.write_bytes(b"int8-onnx")
        return str(int8_onnx)

    mock_model.export.side_effect = fake_export

    cfg = {
        "experiment": {"name": "yolo_int8", "output_dir": str(tmp_path / "out")},
        "model": {
            "architecture": "yolo",
            "variant": "yolov8n",
            "weights_path": str(weights),
            "mlflow_model_uri": model_uri,
        },
        "export": {"formats": ["onnx_int8"], "image_size": 640},
        "calibration": {"dataset": {"dataset_id": dataset_id, "split": "val"}},
    }
    config_path = tmp_path / "opt.yml"
    config_path.write_text(yaml.safe_dump(cfg))
    config = load_optimize_config(config_path)

    with (
        patch("models.optimization.yolo_export.YoloModel", return_value=mock_model),
        patch(
            "models.optimization.yolo_export.onnx_file_metrics",
            return_value={"size_mb": 0.2, "latency_ms_cpu": 3.1},
        ),
    ):
        summary = run_optimize(config)

    assert Path(summary["artifacts"]["onnx_int8"]).exists()
    assert Path(summary["artifacts"]["onnx_int8"]).read_bytes() == b"int8-onnx"
    assert summary["metrics"]["files"]["model_int8.onnx"]["latency_ms_cpu"] == 3.1
