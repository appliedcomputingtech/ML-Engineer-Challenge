"""Inference latency helpers for exported ONNX and TensorRT artifacts."""

from __future__ import annotations

import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from models.optimization.formats import file_size_mb

_DEFAULT_WARMUP = 5
_DEFAULT_RUNS = 20
_TRTEXEC_MEDIAN_RE = re.compile(
    r"GPU Compute Time:.*?median\s*=\s*([\d.]+)\s*ms",
    re.IGNORECASE | re.DOTALL,
)
_TRTEXEC_MEAN_RE = re.compile(
    r"GPU Compute Time:.*?mean\s*=\s*([\d.]+)\s*ms",
    re.IGNORECASE | re.DOTALL,
)


def _median_ms(samples: list[float]) -> float:
    ordered = sorted(samples)
    return ordered[len(ordered) // 2]


def _resolve_onnx_feed(
    session: Any, *, image_size: int, batch_size: int
) -> dict[str, np.ndarray]:
    """Build a float32 feed dict from the first ONNX input."""
    inp = session.get_inputs()[0]
    name = inp.name
    shape = list(inp.shape)
    resolved: list[int] = []
    for idx, dim in enumerate(shape):
        if isinstance(dim, int) and dim > 0:
            resolved.append(dim)
        elif idx == 0:
            resolved.append(batch_size)
        elif idx == 1:
            resolved.append(3)
        else:
            resolved.append(image_size)
    if len(resolved) != 4:
        resolved = [batch_size, 3, image_size, image_size]
    return {name: np.random.randn(*resolved).astype(np.float32)}


def _time_ort_session(
    session: Any,
    feed: dict[str, np.ndarray],
    *,
    warmup: int,
    runs: int,
) -> float:
    for _ in range(warmup):
        session.run(None, feed)
    times: list[float] = []
    for _ in range(runs):
        start = time.perf_counter()
        session.run(None, feed)
        times.append((time.perf_counter() - start) * 1000.0)
    return _median_ms(times)


def benchmark_onnx(
    onnx_path: Path,
    *,
    image_size: int,
    batch_size: int,
    warmup: int = _DEFAULT_WARMUP,
    runs: int = _DEFAULT_RUNS,
    providers: list[str] | None = None,
) -> float:
    """Return median ORT latency in milliseconds for ``providers``."""
    import onnxruntime as ort

    session = ort.InferenceSession(
        str(onnx_path),
        providers=providers or ["CPUExecutionProvider"],
    )
    feed = _resolve_onnx_feed(session, image_size=image_size, batch_size=batch_size)
    return _time_ort_session(session, feed, warmup=warmup, runs=runs)


def benchmark_onnx_cpu(
    onnx_path: Path,
    *,
    image_size: int,
    batch_size: int,
    runs: int = _DEFAULT_RUNS,
    warmup: int = _DEFAULT_WARMUP,
) -> float:
    """Return median CPU ORT latency in milliseconds."""
    return benchmark_onnx(
        onnx_path,
        image_size=image_size,
        batch_size=batch_size,
        warmup=warmup,
        runs=runs,
        providers=["CPUExecutionProvider"],
    )


def benchmark_onnx_gpu(
    onnx_path: Path,
    *,
    image_size: int,
    batch_size: int,
    runs: int = _DEFAULT_RUNS,
    warmup: int = _DEFAULT_WARMUP,
) -> float:
    """Return median CUDA ORT latency, or raise if CUDA EP is unavailable."""
    import onnxruntime as ort

    available = ort.get_available_providers()
    if "CUDAExecutionProvider" not in available:
        raise RuntimeError("CUDAExecutionProvider is not available in onnxruntime")

    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    active = list(session.get_providers())
    if "CUDAExecutionProvider" not in active:
        raise RuntimeError(
            "CUDAExecutionProvider was requested but the ORT session fell back "
            f"to {active}"
        )
    feed = _resolve_onnx_feed(session, image_size=image_size, batch_size=batch_size)
    return _time_ort_session(session, feed, warmup=warmup, runs=runs)


def _parse_trtexec_latency_ms(output: str) -> float:
    match = _TRTEXEC_MEDIAN_RE.search(output) or _TRTEXEC_MEAN_RE.search(output)
    if not match:
        raise RuntimeError(
            f"Could not parse GPU Compute Time from trtexec output:\n{output[-2000:]}"
        )
    return float(match.group(1))


def benchmark_engine_trtexec(
    engine_path: Path,
    *,
    runs: int = _DEFAULT_RUNS,
    warmup_ms: int = 200,
    trtexec_path: str | None = None,
) -> float:
    """Return TensorRT engine latency (ms) via ``trtexec --loadEngine``."""
    binary = trtexec_path or shutil.which("trtexec")
    if not binary:
        raise RuntimeError("trtexec not found on PATH")
    if not engine_path.exists():
        raise FileNotFoundError(f"Engine not found: {engine_path}")

    cmd = [
        binary,
        f"--loadEngine={engine_path}",
        f"--warmUp={warmup_ms}",
        "--duration=0",
        f"--iterations={runs}",
    ]
    completed = subprocess.run(
        cmd,
        check=False,
        capture_output=True,
        text=True,
    )
    output = f"{completed.stdout}\n{completed.stderr}"
    if completed.returncode != 0:
        raise RuntimeError(
            f"trtexec benchmark failed:\ncmd: {' '.join(cmd)}\n{output[-4000:]}"
        )
    return _parse_trtexec_latency_ms(output)


def benchmark_engine_ultralytics(
    engine_path: Path,
    *,
    image_size: int,
    warmup: int = _DEFAULT_WARMUP,
    runs: int = _DEFAULT_RUNS,
) -> float:
    """Time a YOLO TensorRT engine via Ultralytics ``predict``.

    Used when engines were built without ``trtexec`` on PATH (Ultralytics /
    tensorrt Python package path).
    """
    from ultralytics import YOLO

    if not engine_path.exists():
        raise FileNotFoundError(f"Engine not found: {engine_path}")

    model = YOLO(str(engine_path))
    image = np.zeros((image_size, image_size, 3), dtype=np.uint8)
    for _ in range(warmup):
        model.predict(image, verbose=False)
    times: list[float] = []
    for _ in range(runs):
        start = time.perf_counter()
        model.predict(image, verbose=False)
        times.append((time.perf_counter() - start) * 1000.0)
    return _median_ms(times)


def benchmark_engine(
    engine_path: Path,
    *,
    runs: int = _DEFAULT_RUNS,
    warmup_ms: int = 200,
    trtexec_path: str | None = None,
    image_size: int | None = None,
    warmup: int = _DEFAULT_WARMUP,
) -> float:
    """Return engine GPU latency, preferring ``trtexec`` then Ultralytics."""
    errors: list[str] = []

    try:
        return benchmark_engine_trtexec(
            engine_path,
            runs=runs,
            warmup_ms=warmup_ms,
            trtexec_path=trtexec_path,
        )
    except Exception as exc:  # noqa: BLE001 — try fallback
        errors.append(f"trtexec: {exc}")

    if image_size is not None:
        try:
            return benchmark_engine_ultralytics(
                engine_path,
                image_size=image_size,
                warmup=warmup,
                runs=runs,
            )
        except Exception as exc:  # noqa: BLE001 — report all failures
            errors.append(f"ultralytics: {exc}")
    else:
        errors.append(
            "ultralytics: skipped (image_size required for YOLO engine fallback)"
        )

    raise RuntimeError("; ".join(errors))


def onnx_file_metrics(
    path: Path,
    *,
    image_size: int,
    batch_size: int,
    benchmark: bool = True,
    warmup: int = _DEFAULT_WARMUP,
    runs: int = _DEFAULT_RUNS,
) -> dict[str, Any]:
    """Size (+ optional CPU/GPU ORT latency) metrics for an ONNX file."""
    metrics: dict[str, Any] = {"size_mb": file_size_mb(path)}
    if not benchmark:
        return metrics

    errors: list[str] = []
    try:
        metrics["latency_ms_cpu"] = benchmark_onnx_cpu(
            path,
            image_size=image_size,
            batch_size=batch_size,
            warmup=warmup,
            runs=runs,
        )
    except Exception as exc:  # noqa: BLE001 — keep export successful
        errors.append(f"cpu: {exc}")

    try:
        metrics["latency_ms_gpu"] = benchmark_onnx_gpu(
            path,
            image_size=image_size,
            batch_size=batch_size,
            warmup=warmup,
            runs=runs,
        )
    except Exception as exc:  # noqa: BLE001 — GPU is optional
        errors.append(f"gpu: {exc}")

    if errors:
        metrics["latency_error"] = "; ".join(errors)
    return metrics


def engine_file_metrics(
    path: Path,
    *,
    benchmark: bool = True,
    runs: int = _DEFAULT_RUNS,
    warmup_ms: int = 200,
    trtexec_path: str | None = None,
    image_size: int | None = None,
) -> dict[str, Any]:
    """Size (+ optional TensorRT GPU latency) metrics for an engine file."""
    metrics: dict[str, Any] = {"size_mb": file_size_mb(path)}
    if not benchmark:
        return metrics
    try:
        metrics["latency_ms_gpu"] = benchmark_engine(
            path,
            runs=runs,
            warmup_ms=warmup_ms,
            trtexec_path=trtexec_path,
            image_size=image_size,
        )
    except Exception as exc:  # noqa: BLE001 — keep export successful
        metrics["latency_error"] = str(exc)
    return metrics


def format_benchmark_report(metrics: dict[str, Any]) -> str:
    """Pretty-print per-file size / latency metrics for the terminal."""
    files = metrics.get("files") or {}
    if not files:
        return "Benchmark results: (no artifacts)"

    lines = ["Benchmark results:"]
    for name, entry in files.items():
        parts = [f"size={float(entry.get('size_mb', 0.0)):.3f} MB"]
        if "latency_ms_cpu" in entry:
            parts.append(f"cpu={float(entry['latency_ms_cpu']):.3f} ms")
        if "latency_ms_gpu" in entry:
            parts.append(f"gpu={float(entry['latency_ms_gpu']):.3f} ms")
        if "latency_error" in entry and (
            "latency_ms_cpu" not in entry and "latency_ms_gpu" not in entry
        ):
            parts.append(f"latency skipped ({entry['latency_error']})")
        elif "latency_error" in entry and "latency_ms_gpu" not in entry:
            # CPU succeeded but GPU failed — only note GPU skip briefly.
            parts.append("gpu=n/a")
        lines.append(f"  {name}: " + ", ".join(parts))
    return "\n".join(lines)
