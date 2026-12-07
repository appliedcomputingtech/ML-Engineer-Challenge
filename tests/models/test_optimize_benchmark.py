"""Unit tests for optimize inference benchmarking helpers."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from models.optimization.benchmark import (
    benchmark_engine,
    engine_file_metrics,
    format_benchmark_report,
    onnx_file_metrics,
)


def test_format_benchmark_report_includes_cpu_and_gpu():
    report = format_benchmark_report(
        {
            "files": {
                "model.onnx": {
                    "size_mb": 2.5,
                    "latency_ms_cpu": 10.0,
                    "latency_ms_gpu": 3.25,
                },
                "model_fp16.engine": {
                    "size_mb": 1.0,
                    "latency_error": "trtexec not found on PATH",
                },
            }
        }
    )
    assert "Benchmark results:" in report
    assert "model.onnx: size=2.500 MB, cpu=10.000 ms, gpu=3.250 ms" in report
    assert "latency skipped" in report


def test_format_benchmark_report_empty():
    assert format_benchmark_report({}) == "Benchmark results: (no artifacts)"


def test_engine_file_metrics_records_gpu_latency(tmp_path: Path):
    engine = tmp_path / "model.engine"
    engine.write_bytes(b"engine")
    with patch(
        "models.optimization.benchmark.benchmark_engine", return_value=1.5
    ) as mocked:
        metrics = engine_file_metrics(engine, runs=5)
    assert metrics["size_mb"] > 0
    assert metrics["latency_ms_gpu"] == 1.5
    mocked.assert_called_once()


def test_engine_file_metrics_soft_fails(tmp_path: Path):
    engine = tmp_path / "model.engine"
    engine.write_bytes(b"engine")
    with patch(
        "models.optimization.benchmark.benchmark_engine",
        side_effect=RuntimeError("trtexec not found on PATH"),
    ):
        metrics = engine_file_metrics(engine)
    assert "size_mb" in metrics
    assert "latency_ms_gpu" not in metrics
    assert "trtexec not found" in metrics["latency_error"]


def test_onnx_file_metrics_soft_fails_invalid_model(tmp_path: Path):
    onnx = tmp_path / "model.onnx"
    onnx.write_bytes(b"not-onnx")
    metrics = onnx_file_metrics(onnx, image_size=32, batch_size=1, runs=1, warmup=0)
    assert "size_mb" in metrics
    assert "latency_ms_cpu" not in metrics
    assert "latency_error" in metrics


def test_benchmark_engine_parses_trtexec_median(tmp_path: Path):
    engine = tmp_path / "model.engine"
    engine.write_bytes(b"engine")
    completed = MagicMock()
    completed.returncode = 0
    completed.stdout = (
        "[I] GPU Compute Time: min = 0.40 ms, max = 0.90 ms, "
        "mean = 0.55 ms, median = 0.52 ms\n"
    )
    completed.stderr = ""
    with (
        patch(
            "models.optimization.benchmark.shutil.which",
            return_value="/usr/bin/trtexec",
        ),
        patch(
            "models.optimization.benchmark.subprocess.run",
            return_value=completed,
        ) as mocked,
    ):
        latency = benchmark_engine(engine, runs=10, warmup_ms=100)
    assert latency == pytest.approx(0.52)
    cmd = mocked.call_args.args[0]
    assert cmd[0] == "/usr/bin/trtexec"
    assert f"--loadEngine={engine}" in cmd
    assert "--iterations=10" in cmd


def test_benchmark_engine_missing_binary(tmp_path: Path):
    engine = tmp_path / "model.engine"
    engine.write_bytes(b"engine")
    with (
        patch("models.optimization.benchmark.shutil.which", return_value=None),
        pytest.raises(RuntimeError, match="trtexec not found"),
    ):
        benchmark_engine(engine)


def test_benchmark_engine_nonzero_exit(tmp_path: Path):
    engine = tmp_path / "model.engine"
    engine.write_bytes(b"engine")
    completed = MagicMock()
    completed.returncode = 1
    completed.stdout = ""
    completed.stderr = "engine load failed"
    with (
        patch(
            "models.optimization.benchmark.shutil.which",
            return_value="/usr/bin/trtexec",
        ),
        patch(
            "models.optimization.benchmark.subprocess.run",
            return_value=completed,
        ),
        pytest.raises(RuntimeError, match="trtexec benchmark failed"),
    ):
        benchmark_engine(engine)


def test_benchmark_engine_unparseable_output(tmp_path: Path):
    engine = tmp_path / "model.engine"
    engine.write_bytes(b"engine")
    completed = MagicMock()
    completed.returncode = 0
    completed.stdout = "no timing lines here"
    completed.stderr = ""
    with (
        patch(
            "models.optimization.benchmark.shutil.which",
            return_value="/usr/bin/trtexec",
        ),
        patch(
            "models.optimization.benchmark.subprocess.run",
            return_value=completed,
        ),
        pytest.raises(RuntimeError, match="Could not parse GPU Compute Time"),
    ):
        benchmark_engine(engine)


def test_resolve_onnx_feed_uses_input_name_and_dynamic_dims():
    from models.optimization.benchmark import _resolve_onnx_feed

    inp = MagicMock()
    inp.name = "images"
    inp.shape = ["batch", 3, "h", "w"]
    session = MagicMock()
    session.get_inputs.return_value = [inp]

    feed = _resolve_onnx_feed(session, image_size=64, batch_size=2)
    assert list(feed) == ["images"]
    assert feed["images"].shape == (2, 3, 64, 64)
    assert feed["images"].dtype.name == "float32"


def test_resolve_onnx_feed_falls_back_for_non_nchw():
    from models.optimization.benchmark import _resolve_onnx_feed

    inp = MagicMock()
    inp.name = "input"
    inp.shape = [1, 3]
    session = MagicMock()
    session.get_inputs.return_value = [inp]

    feed = _resolve_onnx_feed(session, image_size=32, batch_size=1)
    assert feed["input"].shape == (1, 3, 32, 32)


def test_format_benchmark_report_cpu_only_marks_gpu_na():
    report = format_benchmark_report(
        {
            "files": {
                "model.onnx": {
                    "size_mb": 1.0,
                    "latency_ms_cpu": 2.0,
                    "latency_error": "gpu: CUDAExecutionProvider is not available",
                }
            }
        }
    )
    assert "cpu=2.000 ms" in report
    assert "gpu=n/a" in report


def test_onnx_file_metrics_keeps_latency_error_when_gpu_fails(tmp_path: Path):
    onnx = tmp_path / "model.onnx"
    onnx.write_bytes(b"onnx")
    with (
        patch(
            "models.optimization.benchmark.benchmark_onnx_cpu",
            return_value=4.5,
        ),
        patch(
            "models.optimization.benchmark.benchmark_onnx_gpu",
            side_effect=RuntimeError("CUDAExecutionProvider is not available"),
        ),
    ):
        metrics = onnx_file_metrics(onnx, image_size=32, batch_size=1)
    assert metrics["latency_ms_cpu"] == 4.5
    assert "latency_ms_gpu" not in metrics
    assert "gpu:" in metrics["latency_error"]


def test_benchmark_onnx_gpu_rejects_cpu_fallback(tmp_path: Path):
    from models.optimization.benchmark import benchmark_onnx_gpu

    onnx = tmp_path / "model.onnx"
    onnx.write_bytes(b"onnx")

    fake_ort = MagicMock()
    fake_ort.get_available_providers.return_value = [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    session = MagicMock()
    session.get_providers.return_value = ["CPUExecutionProvider"]
    onnx_input = MagicMock()
    onnx_input.name = "input"
    onnx_input.shape = [1, 3, 32, 32]
    session.get_inputs.return_value = [onnx_input]
    fake_ort.InferenceSession.return_value = session

    with (
        patch.dict("sys.modules", {"onnxruntime": fake_ort}),
        pytest.raises(RuntimeError, match="fell back"),
    ):
        benchmark_onnx_gpu(onnx, image_size=32, batch_size=1, runs=1, warmup=0)


def test_benchmark_engine_falls_back_to_ultralytics(tmp_path: Path):
    from models.optimization.benchmark import benchmark_engine

    engine = tmp_path / "model.engine"
    engine.write_bytes(b"engine")
    with (
        patch(
            "models.optimization.benchmark.benchmark_engine_trtexec",
            side_effect=RuntimeError("trtexec not found on PATH"),
        ),
        patch(
            "models.optimization.benchmark.benchmark_engine_ultralytics",
            return_value=2.25,
        ) as mocked,
    ):
        latency = benchmark_engine(engine, image_size=640, runs=3)
    assert latency == 2.25
    mocked.assert_called_once()


def test_engine_file_metrics_passes_image_size_for_fallback(tmp_path: Path):
    engine = tmp_path / "model.engine"
    engine.write_bytes(b"engine")
    with patch(
        "models.optimization.benchmark.benchmark_engine",
        return_value=0.75,
    ) as mocked:
        metrics = engine_file_metrics(engine, image_size=640)
    assert metrics["latency_ms_gpu"] == 0.75
    assert mocked.call_args.kwargs["image_size"] == 640
