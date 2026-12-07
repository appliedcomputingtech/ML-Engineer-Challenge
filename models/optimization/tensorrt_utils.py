"""TensorRT availability checks, engine attempts, and ONNX→engine builds."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from models.optimization.formats import ENGINE_FORMATS, ENGINE_FP16, ENGINE_INT8


@dataclass
class TensorRTStatus:
    """Whether TensorRT tooling is usable on this machine."""

    available: bool
    reason: str | None = None
    trtexec_path: str | None = None
    cuda_available: bool = False
    gpu_name: str | None = None


def probe_tensorrt(*, require_trtexec: bool = False) -> TensorRTStatus:
    """Detect CUDA + TensorRT tooling availability.

    TensorRT system libraries / ``trtexec`` live outside uv-managed packages.
    A missing stack is reported so callers can skip engine builds.

    Args:
        require_trtexec: If True (classifier ``trtexec`` path), only treat
            TensorRT as available when ``trtexec`` is on ``PATH``. If False
            (YOLO / Ultralytics), the ``tensorrt`` Python package alone is
            enough.
    """
    cuda_available = False
    gpu_name = None
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        cuda_available = False

    if not cuda_available:
        return TensorRTStatus(
            available=False,
            reason="CUDA is not available",
            cuda_available=False,
        )

    trtexec = shutil.which("trtexec")
    if trtexec:
        return TensorRTStatus(
            available=True,
            trtexec_path=trtexec,
            cuda_available=True,
            gpu_name=gpu_name,
        )

    if require_trtexec:
        return TensorRTStatus(
            available=False,
            reason=(
                "trtexec not found on PATH (required for classifier engine "
                "exports). Install NVIDIA TensorRT so `trtexec` is available."
            ),
            cuda_available=True,
            gpu_name=gpu_name,
        )

    try:
        import tensorrt  # noqa: F401

        return TensorRTStatus(
            available=True,
            reason="tensorrt Python package present (no trtexec on PATH)",
            cuda_available=True,
            gpu_name=gpu_name,
        )
    except ImportError:
        return TensorRTStatus(
            available=False,
            reason=(
                "TensorRT not found: install NVIDIA TensorRT (system) so "
                "`trtexec` is on PATH, or `pip/uv` install tensorrt matching your CUDA"
            ),
            cuda_available=True,
            gpu_name=gpu_name,
        )


def build_engine_with_trtexec(
    onnx_path: Path,
    engine_path: Path,
    *,
    fp16: bool = False,
    int8: bool = False,
    workspace_gb: float = 4.0,
    calib_cache: Path | None = None,
    trtexec_path: str | None = None,
) -> dict[str, Any]:
    """Build a TensorRT engine from ONNX via ``trtexec``.

    Args:
        onnx_path: Source ONNX model.
        engine_path: Destination ``.engine`` path.
        fp16: Enable FP16 tactics.
        int8: Enable INT8 tactics (requires calib cache for best results).
        workspace_gb: Builder workspace in GiB.
        calib_cache: Optional INT8 calibration cache path.
        trtexec_path: Explicit ``trtexec`` binary; otherwise uses PATH.

    Returns:
        Metadata about the build command and outputs.

    Raises:
        RuntimeError: If ``trtexec`` is missing or the build fails.
        FileNotFoundError: If ``onnx_path`` does not exist.
    """
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

    binary = trtexec_path or shutil.which("trtexec")
    if not binary:
        raise RuntimeError("trtexec not found on PATH")

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    workspace_bytes = int(workspace_gb * (1 << 30))

    cmd = [
        binary,
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        f"--memPoolSize=workspace:{workspace_bytes}",
    ]
    if fp16:
        cmd.append("--fp16")
    if int8:
        cmd.append("--int8")
        if calib_cache is not None:
            cmd.append(f"--calib={calib_cache}")

    completed = subprocess.run(
        cmd,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "trtexec failed:\n"
            f"cmd: {' '.join(cmd)}\n"
            f"stdout:\n{completed.stdout[-4000:]}\n"
            f"stderr:\n{completed.stderr[-4000:]}"
        )
    if not engine_path.exists():
        raise RuntimeError(f"trtexec succeeded but engine missing: {engine_path}")

    return {
        "engine_path": str(engine_path),
        "command": cmd,
        "fp16": fp16,
        "int8": int8,
    }


def tensorrt_environment_metadata(status: TensorRTStatus) -> dict[str, Any]:
    """Serialize TensorRT / GPU environment details for manifests."""
    meta: dict[str, Any] = {
        "available": status.available,
        "reason": status.reason,
        "cuda_available": status.cuda_available,
        "gpu_name": status.gpu_name,
        "trtexec_path": status.trtexec_path,
    }
    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            meta["compute_capability"] = f"{major}.{minor}"
            meta["cuda_version"] = getattr(torch.version, "cuda", None)
    except Exception:
        pass
    try:
        import tensorrt as trt

        meta["tensorrt_version"] = getattr(trt, "__version__", None)
    except Exception:
        meta["tensorrt_version"] = None
    return meta


def attempt_engines(
    requested_formats: set[str],
    *,
    build_fp16: Callable[[], Path] | None = None,
    build_int8: Callable[[], Path] | None = None,
    require_trtexec: bool = False,
) -> tuple[dict[str, str | None], dict[str, str], dict[str, Any]]:
    """Try requested engine builds; skip cleanly when TRT is unavailable.

    Args:
        requested_formats: Formats from the optimize config.
        build_fp16: Callable that builds and returns the fp16 engine path.
        build_int8: Callable that builds and returns the int8 engine path.
        require_trtexec: Forwarded to ``probe_tensorrt`` (True for classifier
            ``trtexec`` builds).

    Returns:
        ``(artifacts, skipped, tensorrt_metadata)`` where artifact keys are
        ``engine_fp16`` / ``engine_int8``.
    """
    wanted = requested_formats & ENGINE_FORMATS
    artifacts: dict[str, str | None] = {}
    skipped: dict[str, str] = {}

    status = probe_tensorrt(require_trtexec=require_trtexec)
    trt_meta = tensorrt_environment_metadata(status)

    if not wanted:
        return artifacts, skipped, trt_meta

    if not status.available:
        reason = status.reason or "TensorRT unavailable"
        for fmt in sorted(wanted):
            skipped[fmt] = reason
            artifacts[fmt] = None
        return artifacts, skipped, trt_meta

    if ENGINE_FP16 in wanted:
        if build_fp16 is None:
            skipped[ENGINE_FP16] = "No fp16 engine builder provided"
            artifacts[ENGINE_FP16] = None
        else:
            try:
                path = build_fp16()
                artifacts[ENGINE_FP16] = str(path)
            except Exception as exc:  # noqa: BLE001 — keep other artifacts
                skipped[ENGINE_FP16] = str(exc)
                artifacts[ENGINE_FP16] = None

    if ENGINE_INT8 in wanted:
        if build_int8 is None:
            skipped[ENGINE_INT8] = "No int8 engine builder provided"
            artifacts[ENGINE_INT8] = None
        else:
            try:
                path = build_int8()
                artifacts[ENGINE_INT8] = str(path)
            except Exception as exc:  # noqa: BLE001 — keep other artifacts
                skipped[ENGINE_INT8] = str(exc)
                artifacts[ENGINE_INT8] = None

    return artifacts, skipped, trt_meta
