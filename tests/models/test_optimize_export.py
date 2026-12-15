"""Smoke tests for classifier ONNX export and TensorRT skip behavior."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from models.architectures.efficientnet import EfficientNetModel
from models.optimization.config import (
    ClassifyCalibrationConfig,
    ClassifyOptimizeConfig,
    ExportConfig,
    OptimizeExperimentConfig,
    OptimizeModelConfig,
    load_optimize_config,
)
from models.optimization.onnx_export import export_classifier_onnx
from models.optimization.ort_quantize import OrtCalibrationReader
from models.optimization.pipeline import run_optimize
from models.optimization.tensorrt_utils import (
    TensorRTStatus,
    build_engine_with_trtexec,
)


@pytest.fixture(autouse=True)
def _disable_optimize_mlflow_logging(monkeypatch):
    """Keep path-based optimize tests from writing to the real MLflow store."""
    from models.mlflow_tracking.stage_runs import OptimizeTrackingResult

    monkeypatch.setattr(
        "models.optimization.pipeline.log_optimize_run",
        lambda *args, **kwargs: OptimizeTrackingResult(run_id="test-optimize-run"),
    )


@pytest.fixture
def tiny_checkpoint(tmp_path: Path) -> Path:
    model = EfficientNetModel(
        variant="efficientnet_b0",
        num_classes=5,
        pretrained=False,
        device="cpu",
    )
    path = tmp_path / "best.pt"
    model.save(str(path))
    return path


def test_classifier_onnx_export_skips_tensorrt(
    tmp_path: Path, tiny_checkpoint: Path, mlflow_env: Path
):
    from tests.models.conftest import register_local_checkpoint

    model_uri = register_local_checkpoint("eff_opt_export", tiny_checkpoint)
    out_dir = tmp_path / "artifacts"
    cfg = {
        "experiment": {"name": "eff_opt", "output_dir": str(out_dir)},
        "model": {
            "architecture": "efficientnet",
            "variant": "efficientnet_b0",
            "num_classes": 5,
            "weights_path": str(tiny_checkpoint),
            "mlflow_model_uri": model_uri,
        },
        "export": {
            "formats": ["onnx", "engine_fp16"],
            "image_size": 64,
            "batch_size": 1,
            "opset": 18,
        },
        "calibration": {},
        "tensorrt": {"workspace_gb": 1},
    }
    config_path = tmp_path / "opt.yml"
    config_path.write_text(yaml.safe_dump(cfg))
    config = load_optimize_config(config_path)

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

    export_dir = Path(summary["export_dir"])
    assert (export_dir / "model.onnx").exists()
    assert (export_dir / "manifest.json").exists()
    assert (export_dir / "export_metrics.json").exists()
    assert summary["artifacts"]["onnx_fp32"]
    assert summary["skipped"]["engine_fp16"]
    assert not (export_dir / "model_fp16.engine").exists()
    assert "metrics" in summary
    assert "model.onnx" in summary["metrics"]["files"]
    assert "size_mb" in summary["metrics"]["files"]["model.onnx"]


def test_export_onnx_helper_runs(tiny_checkpoint: Path, tmp_path: Path):
    config = ClassifyOptimizeConfig(
        experiment=OptimizeExperimentConfig(name="t", output_dir=str(tmp_path)),
        model=OptimizeModelConfig(
            architecture="efficientnet",
            variant="efficientnet_b0",
            weights_path=str(tiny_checkpoint),
            num_classes=5,
        ),
        export=ExportConfig(formats=["onnx"], image_size=32, batch_size=1),
        calibration=ClassifyCalibrationConfig(),
    )
    from models.optimization.classify_export import load_classifier

    model = load_classifier(config, torch.device("cpu"))
    out = tmp_path / "model.onnx"
    export_classifier_onnx(
        model,
        out,
        image_size=32,
        batch_size=1,
        opset=18,
        device=torch.device("cpu"),
    )
    assert out.exists() and out.stat().st_size > 0


def test_load_classifier_pretrained_when_weights_omitted(tmp_path: Path):
    config = ClassifyOptimizeConfig(
        experiment=OptimizeExperimentConfig(name="t", output_dir=str(tmp_path)),
        model=OptimizeModelConfig(
            architecture="resnet",
            variant="resnet18",
            weights_path=None,
            num_classes=7,
        ),
        export=ExportConfig(formats=["onnx"], image_size=32, batch_size=1),
        calibration=ClassifyCalibrationConfig(),
    )
    from models.optimization.classify_export import load_classifier

    with patch(
        "models.optimization.classify_export.ResNetModel"
    ) as mock_cls:
        mock_cls.return_value = MagicMock()
        load_classifier(config, torch.device("cpu"))
        kwargs = mock_cls.call_args.kwargs
        assert kwargs["pretrained"] is True
        assert kwargs["weights_path"] is None
        assert kwargs["num_classes"] == 7


def test_ort_calibration_reader_limits_batches():
    images = torch.randn(4, 3, 8, 8)
    targets = torch.zeros(4, dtype=torch.long)
    loader = DataLoader(TensorDataset(images, targets), batch_size=2)
    reader = OrtCalibrationReader(loader, input_name="input", max_batches=1)

    first = reader.get_next()
    assert first is not None
    assert first["input"].shape == (2, 3, 8, 8)
    assert reader.get_next() is None


def test_classifier_int8_path_with_mocked_quantize(
    tmp_path: Path, tiny_checkpoint: Path, mlflow_env: Path, catalog_db: Path
):
    from tests.models.conftest import register_folder_dataset, register_local_checkpoint

    model_uri = register_local_checkpoint("eff_int8_export", tiny_checkpoint)
    calib_root = tmp_path / "calib"
    (calib_root / "class_a").mkdir(parents=True)
    dataset_id = register_folder_dataset(calib_root, "export_int8_folder")
    cfg = {
        "experiment": {"name": "eff_int8", "output_dir": str(tmp_path / "out")},
        "model": {
            "architecture": "efficientnet",
            "variant": "efficientnet_b0",
            "num_classes": 5,
            "weights_path": str(tiny_checkpoint),
            "mlflow_model_uri": model_uri,
        },
        "export": {
            "formats": ["onnx", "onnx_int8"],
            "image_size": 32,
            "batch_size": 1,
        },
        "calibration": {
            "dataset": {"dataset_id": dataset_id, "split": "val"},
            "transforms": {"name": "imagenet_classify", "version": "1"},
            "max_batches": 1,
            "num_workers": 0,
        },
    }
    config_path = tmp_path / "opt.yml"
    config_path.write_text(yaml.safe_dump(cfg))
    config = load_optimize_config(config_path)

    fake_loader = DataLoader(
        TensorDataset(torch.randn(2, 3, 32, 32), torch.zeros(2, dtype=torch.long)),
        batch_size=1,
    )

    def fake_quantize(fp32_onnx, int8_onnx, loader, *, max_batches):
        assert fp32_onnx.exists()
        assert max_batches == 1
        int8_onnx.write_bytes(b"int8")
        return int8_onnx

    with (
        patch(
            "models.optimization.classify_export.build_calibration_loader",
            return_value=fake_loader,
        ),
        patch(
            "models.optimization.classify_export.quantize_onnx_static",
            side_effect=fake_quantize,
        ),
        patch(
            "models.optimization.classify_export.onnx_file_metrics",
            return_value={"size_mb": 1.0, "latency_ms_cpu": 1.23},
        ),
    ):
        summary = run_optimize(config)

    export_dir = Path(summary["export_dir"])
    assert (export_dir / "model.onnx").exists()
    assert (export_dir / "model_int8.onnx").exists()
    assert summary["artifacts"]["onnx_int8"]
    export_metrics = json.loads((export_dir / "export_metrics.json").read_text())
    assert export_metrics["files"]["model_int8.onnx"]["latency_ms_cpu"] == 1.23


def test_build_engine_with_trtexec_mocked_success(tmp_path: Path):
    onnx = tmp_path / "model.onnx"
    onnx.write_bytes(b"onnx")
    engine = tmp_path / "model.engine"

    completed = MagicMock()
    completed.returncode = 0
    completed.stdout = ""
    completed.stderr = ""

    def fake_run(cmd, check, capture_output, text):
        engine.write_bytes(b"engine")
        return completed

    with patch(
        "models.optimization.tensorrt_utils.subprocess.run", side_effect=fake_run
    ):
        result = build_engine_with_trtexec(
            onnx,
            engine,
            fp16=True,
            trtexec_path="/usr/bin/trtexec",
        )

    assert result["fp16"] is True
    assert Path(result["engine_path"]).exists()


def test_build_engine_with_trtexec_missing_onnx(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="ONNX model not found"):
        build_engine_with_trtexec(
            tmp_path / "missing.onnx",
            tmp_path / "out.engine",
            trtexec_path="/usr/bin/trtexec",
        )


def test_attempt_engines_skips_when_unavailable():
    from models.optimization.tensorrt_utils import attempt_engines

    unavailable = TensorRTStatus(
        available=False,
        reason="CUDA is not available",
        cuda_available=False,
    )
    with patch(
        "models.optimization.tensorrt_utils.probe_tensorrt", return_value=unavailable
    ):
        artifacts, skipped, meta = attempt_engines(
            {"engine_fp16", "onnx"},
            build_fp16=lambda: Path("x.engine"),
        )
    assert artifacts["engine_fp16"] is None
    assert skipped["engine_fp16"] == "CUDA is not available"
    assert meta["available"] is False
