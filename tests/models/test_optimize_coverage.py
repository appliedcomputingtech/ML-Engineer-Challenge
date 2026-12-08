"""Extra optimize tests targeting coverage gaps (engines, ORT, TRT, YOLO)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from models.architectures.efficientnet import EfficientNetModel
from models.optimization.classify_export import export_classifier, load_classifier
from models.optimization.config import (
    ClassifyCalibrationConfig,
    ClassifyOptimizeConfig,
    DetectCalibrationConfig,
    DetectOptimizeConfig,
    ExportConfig,
    OptimizeExperimentConfig,
    OptimizeModelConfig,
    TensorRTConfig,
    load_optimize_config,
)
from models.optimization.onnx_export import export_classifier_onnx
from models.optimization.ort_quantize import (
    OrtCalibrationReader,
    build_calibration_loader,
    quantize_onnx_static,
)
from models.optimization.tensorrt_utils import (
    TensorRTStatus,
    attempt_engines,
    build_engine_with_trtexec,
    probe_tensorrt,
)
from models.optimization.yolo_export import export_yolo
from models.training.config import DatasetSpec


@pytest.fixture
def tiny_checkpoint(tmp_path: Path) -> Path:
    model = EfficientNetModel(
        variant="efficientnet_b0",
        num_classes=3,
        pretrained=False,
        device="cpu",
    )
    path = tmp_path / "best.pt"
    model.save(str(path))
    return path


def _available_trt() -> TensorRTStatus:
    return TensorRTStatus(
        available=True,
        trtexec_path="/usr/bin/trtexec",
        cuda_available=True,
        gpu_name="FakeGPU",
    )


def test_attempt_engines_success_and_builder_failure():
    with patch(
        "models.optimization.tensorrt_utils.probe_tensorrt", return_value=_available_trt()
    ):
        artifacts, skipped, _meta = attempt_engines(
            {"engine_fp16", "engine_int8"},
            build_fp16=lambda: (_ for _ in ()).throw(RuntimeError("fp16 boom")),
            build_int8=lambda: Path("/tmp/int8.engine"),
        )
    assert artifacts["engine_fp16"] is None
    assert skipped["engine_fp16"] == "fp16 boom"
    assert artifacts["engine_int8"] == "/tmp/int8.engine"

    with patch(
        "models.optimization.tensorrt_utils.probe_tensorrt", return_value=_available_trt()
    ):
        artifacts, skipped, _meta = attempt_engines(
            {"engine_int8"},
            build_int8=lambda: (_ for _ in ()).throw(RuntimeError("int8 boom")),
        )
    assert artifacts["engine_int8"] is None
    assert skipped["engine_int8"] == "int8 boom"


def test_attempt_engines_missing_builders():
    with patch(
        "models.optimization.tensorrt_utils.probe_tensorrt", return_value=_available_trt()
    ):
        artifacts, skipped, _meta = attempt_engines(
            {"engine_fp16", "engine_int8"},
            build_fp16=None,
            build_int8=None,
        )
    assert artifacts["engine_fp16"] is None
    assert artifacts["engine_int8"] is None
    assert "No fp16 engine builder" in skipped["engine_fp16"]
    assert "No int8 engine builder" in skipped["engine_int8"]


def test_attempt_engines_no_engine_formats():
    with patch(
        "models.optimization.tensorrt_utils.probe_tensorrt", return_value=_available_trt()
    ):
        artifacts, skipped, meta = attempt_engines(
            {"onnx"}, build_fp16=lambda: Path("x")
        )
    assert artifacts == {}
    assert skipped == {}
    assert meta["available"] is True


def test_ort_calibration_reader_stop_iteration():
    loader = DataLoader(
        TensorDataset(torch.randn(1, 3, 8, 8), torch.zeros(1, dtype=torch.long)),
        batch_size=1,
    )
    reader = OrtCalibrationReader(loader, "input", max_batches=5)
    assert reader.get_next() is not None
    assert reader.get_next() is None


def test_build_calibration_loader_and_quantize(
    tmp_path: Path, tiny_checkpoint: Path
):
    class_dir = tmp_path / "calib" / "class_a"
    class_dir.mkdir(parents=True)
    Image.new("RGB", (32, 32), color=(128, 64, 32)).save(class_dir / "a.png")

    config = ClassifyOptimizeConfig(
        experiment=OptimizeExperimentConfig(name="q", output_dir=str(tmp_path / "out")),
        model=OptimizeModelConfig(
            architecture="efficientnet",
            variant="efficientnet_b0",
            weights_path=str(tiny_checkpoint),
            num_classes=3,
        ),
        export=ExportConfig(
            formats=["onnx_int8"], image_size=32, batch_size=1, opset=18
        ),
        calibration=ClassifyCalibrationConfig(
            dataset=DatasetSpec(
                name="image_folder",
                root=str(tmp_path / "calib"),
                split="val",
            ),
            transforms_recipe="imagenet_classify",
            max_batches=1,
            num_workers=0,
        ),
    )

    loader = build_calibration_loader(config)
    assert len(loader) >= 1

    model = load_classifier(config, torch.device("cpu"))
    onnx_path = tmp_path / "model.onnx"
    int8_path = tmp_path / "model_int8.onnx"
    export_classifier_onnx(
        model,
        onnx_path,
        image_size=32,
        batch_size=1,
        opset=18,
        device=torch.device("cpu"),
    )
    quantize_onnx_static(onnx_path, int8_path, loader, max_batches=1)
    assert int8_path.exists() and int8_path.stat().st_size > 0


def test_classify_engine_builders_invoked(tmp_path: Path, tiny_checkpoint: Path):
    calib_root = tmp_path / "calib"
    (calib_root / "class_a").mkdir(parents=True)
    from PIL import Image

    Image.new("RGB", (32, 32), color=(1, 2, 3)).save(calib_root / "class_a" / "a.png")

    config = ClassifyOptimizeConfig(
        experiment=OptimizeExperimentConfig(name="e", output_dir=str(tmp_path / "out")),
        model=OptimizeModelConfig(
            architecture="efficientnet",
            variant="efficientnet_b0",
            weights_path=str(tiny_checkpoint),
            num_classes=3,
        ),
        export=ExportConfig(
            formats=["onnx", "onnx_int8", "engine_fp16", "engine_int8"],
            image_size=32,
            batch_size=1,
            opset=18,
        ),
        calibration=ClassifyCalibrationConfig(
            dataset=DatasetSpec(
                name="image_folder", root=str(calib_root), split="val"
            ),
            transforms_recipe="imagenet_classify",
            max_batches=1,
            num_workers=0,
        ),
        tensorrt=TensorRTConfig(workspace_gb=1),
    )

    def fake_build(onnx_path, engine_path, **kwargs):
        engine_path.write_bytes(b"engine")
        return {"engine_path": str(engine_path), "fp16": True, "int8": False}

    def fake_quantize(fp32_onnx, int8_onnx, loader, *, max_batches):
        # Calibration batches must match export.batch_size (1).
        batch = next(iter(loader))[0]
        assert batch.shape[0] == 1
        int8_onnx.write_bytes(b"int8")
        return int8_onnx

    with (
        patch(
            "models.optimization.tensorrt_utils.probe_tensorrt", return_value=_available_trt()
        ),
        patch(
            "models.optimization.classify_export.build_engine_with_trtexec",
            side_effect=fake_build,
        ),
        patch(
            "models.optimization.classify_export.quantize_onnx_static",
            side_effect=fake_quantize,
        ),
        patch(
            "models.optimization.classify_export.onnx_file_metrics",
            return_value={"size_mb": 1.0, "latency_ms_cpu": 0.5},
        ),
        patch(
            "models.optimization.classify_export.engine_file_metrics",
            return_value={"size_mb": 0.5, "latency_ms_gpu": 0.2},
        ),
    ):
        result = export_classifier(config)

    assert Path(result.artifacts["engine_fp16"]).exists()
    assert Path(result.artifacts["engine_int8"]).exists()
    assert Path(result.artifacts["onnx_int8"]).exists()
    assert result.metrics["files"]["model_fp16.engine"]["latency_ms_gpu"] == 0.2
    assert result.metrics["files"]["model_int8.engine"]["latency_ms_gpu"] == 0.2


def test_resolve_int8_engine_inputs_prefers_qdq(tmp_path: Path, tiny_checkpoint: Path):
    from models.optimization.classify_export import _resolve_int8_engine_inputs

    onnx = tmp_path / "model.onnx"
    int8 = tmp_path / "model_int8.onnx"
    cache = tmp_path / "calib.cache"
    onnx.write_bytes(b"fp32")
    int8.write_bytes(b"qdq")
    config = ClassifyOptimizeConfig(
        experiment=OptimizeExperimentConfig(name="e", output_dir=str(tmp_path)),
        model=OptimizeModelConfig(
            architecture="efficientnet",
            variant="efficientnet_b0",
            weights_path=str(tiny_checkpoint),
            num_classes=3,
        ),
        export=ExportConfig(formats=["engine_int8"]),
        calibration=ClassifyCalibrationConfig(),
    )
    source, calib = _resolve_int8_engine_inputs(
        formats={"engine_int8"},
        onnx_path=onnx,
        int8_path=int8,
        calib_cache=cache,
        config=config,
    )
    assert source == int8
    assert calib is None


def test_resolve_int8_engine_inputs_requires_cache_or_qdq(
    tmp_path: Path, tiny_checkpoint: Path
):
    from models.optimization.classify_export import _resolve_int8_engine_inputs

    onnx = tmp_path / "model.onnx"
    int8 = tmp_path / "model_int8.onnx"
    cache = tmp_path / "calib.cache"
    onnx.write_bytes(b"fp32")
    config = ClassifyOptimizeConfig(
        experiment=OptimizeExperimentConfig(name="e", output_dir=str(tmp_path)),
        model=OptimizeModelConfig(
            architecture="efficientnet",
            variant="efficientnet_b0",
            weights_path=str(tiny_checkpoint),
            num_classes=3,
        ),
        export=ExportConfig(formats=["engine_int8"]),
        calibration=ClassifyCalibrationConfig(),
    )
    with pytest.raises(RuntimeError, match="onnx_int8|calib.cache"):
        _resolve_int8_engine_inputs(
            formats={"engine_int8"},
            onnx_path=onnx,
            int8_path=int8,
            calib_cache=cache,
            config=config,
        )


def test_yolo_engine_builders_invoked(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("path: .\ntrain: images\nval: images\nnames: {0: a}\n")

    mock_model = MagicMock()

    def fake_export(**kwargs):
        fmt = kwargs.get("format")
        if fmt == "onnx":
            path = tmp_path / ("int8.onnx" if kwargs.get("int8") else "fp32.onnx")
        else:
            path = tmp_path / (
                "int8.engine" if kwargs.get("int8") else "fp16.engine"
            )
        path.write_bytes(b"payload")
        return str(path)

    mock_model.export.side_effect = fake_export

    config = DetectOptimizeConfig(
        experiment=OptimizeExperimentConfig(name="y", output_dir=str(tmp_path / "out")),
        model=OptimizeModelConfig(
            architecture="yolo",
            variant="yolov8n",
            weights_path=str(weights),
        ),
        export=ExportConfig(
            formats=["onnx", "onnx_int8", "engine_fp16", "engine_int8"],
            image_size=64,
            batch_size=1,
            opset=18,
        ),
        calibration=DetectCalibrationConfig(yolo_data_yaml=str(data_yaml.resolve())),
    )

    with (
        patch("models.optimization.yolo_export.YoloModel", return_value=mock_model),
        patch(
            "models.optimization.tensorrt_utils.probe_tensorrt", return_value=_available_trt()
        ),
        patch(
            "models.optimization.yolo_export.onnx_file_metrics",
            return_value={"size_mb": 1.0, "latency_ms_cpu": 1.0},
        ),
        patch(
            "models.optimization.yolo_export.engine_file_metrics",
            return_value={"size_mb": 0.5, "latency_ms_gpu": 0.3},
        ),
    ):
        result = export_yolo(config)

    assert result.artifacts["onnx_fp32"]
    assert result.artifacts["onnx_int8"]
    assert result.artifacts["engine_fp16"]
    assert result.artifacts["engine_int8"]
    assert result.metrics["files"]["model_fp16.engine"]["latency_ms_gpu"] == 0.3


def test_yolo_int8_export_failure_is_skipped(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("path: .\ntrain: images\nval: images\nnames: {0: a}\n")

    mock_model = MagicMock()
    mock_model.export.side_effect = RuntimeError("export failed")

    config = DetectOptimizeConfig(
        experiment=OptimizeExperimentConfig(name="y", output_dir=str(tmp_path / "out")),
        model=OptimizeModelConfig(
            architecture="yolo",
            variant="yolov8n",
            weights_path=str(weights),
        ),
        export=ExportConfig(formats=["onnx_int8"], image_size=64, opset=18),
        calibration=DetectCalibrationConfig(yolo_data_yaml=str(data_yaml.resolve())),
    )

    with patch("models.optimization.yolo_export.YoloModel", return_value=mock_model):
        result = export_yolo(config)

    assert result.artifacts["onnx_int8"] is None
    assert "export failed" in result.skipped["onnx_int8"]


def test_build_engine_trtexec_missing_binary(tmp_path: Path):
    onnx = tmp_path / "m.onnx"
    onnx.write_bytes(b"onnx")
    with (
        patch("models.optimization.tensorrt_utils.shutil.which", return_value=None),
        pytest.raises(RuntimeError, match="trtexec not found"),
    ):
        build_engine_with_trtexec(onnx, tmp_path / "out.engine")


def test_build_engine_trtexec_nonzero_exit(tmp_path: Path):
    onnx = tmp_path / "m.onnx"
    onnx.write_bytes(b"onnx")
    completed = MagicMock(returncode=1, stdout="out", stderr="err")
    with (
        patch(
            "models.optimization.tensorrt_utils.subprocess.run", return_value=completed
        ),
        pytest.raises(RuntimeError, match="trtexec failed"),
    ):
        build_engine_with_trtexec(
            onnx, tmp_path / "out.engine", trtexec_path="/usr/bin/trtexec", int8=True,
            calib_cache=tmp_path / "calib.cache",
        )


def test_build_engine_trtexec_missing_output(tmp_path: Path):
    onnx = tmp_path / "m.onnx"
    onnx.write_bytes(b"onnx")
    completed = MagicMock(returncode=0, stdout="", stderr="")
    with (
        patch(
            "models.optimization.tensorrt_utils.subprocess.run", return_value=completed
        ),
        pytest.raises(RuntimeError, match="engine missing"),
    ):
        build_engine_with_trtexec(
            onnx, tmp_path / "out.engine", trtexec_path="/usr/bin/trtexec", fp16=True
        )


def test_probe_tensorrt_cuda_without_trtexec():
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_name", return_value="Fake"),
        patch("models.optimization.tensorrt_utils.shutil.which", return_value=None),
        # ``import tensorrt`` raises ModuleNotFoundError when mapped to None.
        patch.dict("sys.modules", {"tensorrt": None}),
    ):
        status = probe_tensorrt()
    assert status.available is False
    assert status.cuda_available is True
    assert "TensorRT not found" in (status.reason or "")


def test_probe_tensorrt_require_trtexec_ignores_python_package():
    import types

    fake_mod = types.ModuleType("tensorrt")
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_name", return_value="Fake"),
        patch("models.optimization.tensorrt_utils.shutil.which", return_value=None),
        patch.dict("sys.modules", {"tensorrt": fake_mod}),
    ):
        status_yolo = probe_tensorrt(require_trtexec=False)
        status_cls = probe_tensorrt(require_trtexec=True)
    assert status_yolo.available is True
    assert status_cls.available is False
    assert "trtexec not found" in (status_cls.reason or "")


def test_load_classifier_unknown_architecture(tiny_checkpoint: Path, tmp_path: Path):
    config = ClassifyOptimizeConfig(
        experiment=OptimizeExperimentConfig(name="x", output_dir=str(tmp_path)),
        model=OptimizeModelConfig(
            architecture="resnet",
            variant="resnet18",
            weights_path=str(tiny_checkpoint),
            num_classes=3,
        ),
        export=ExportConfig(formats=["onnx"]),
        calibration=ClassifyCalibrationConfig(),
    )
    # Force bad architecture after construction
    config.model.architecture = "not_a_model"
    with pytest.raises(ValueError, match="Not a classifier architecture"):
        load_classifier(config, torch.device("cpu"))


def test_config_validation_edge_cases(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"x")

    def dump(payload: dict) -> Path:
        path = tmp_path / "cfg.yml"
        path.write_text(yaml.safe_dump(payload))
        return path

    base = {
        "experiment": {"name": "e", "output_dir": str(tmp_path / "o")},
        "model": {
            "architecture": "efficientnet",
            "variant": "efficientnet_b0",
            "num_classes": 2,
            "weights_path": str(weights),
            "mlflow_model_uri": "models:/test_model/1",
        },
        "export": {"formats": ["onnx"]},
    }

    with pytest.raises(FileNotFoundError, match="Optimize config not found"):
        load_optimize_config(tmp_path / "missing.yml")

    (tmp_path / "cfg.yml").write_text("just a string\n")
    with pytest.raises(ValueError, match="root must be a mapping"):
        load_optimize_config(tmp_path / "cfg.yml")

    payload = {**base, "export": "bad"}
    with pytest.raises(ValueError, match="export must be a mapping"):
        load_optimize_config(dump(payload))

    payload = {**base, "calibration": ["not", "a", "mapping"]}
    with pytest.raises(ValueError, match="calibration must be a mapping"):
        load_optimize_config(dump(payload))

    payload = {**base, "tensorrt": ["not", "a", "mapping"]}
    with pytest.raises(ValueError, match="tensorrt must be a mapping"):
        load_optimize_config(dump(payload))

    payload = {
        **base,
        "model": {**base["model"], "architecture": "transformer"},
    }
    with pytest.raises(ValueError, match="Unsupported architecture"):
        load_optimize_config(dump(payload))

    payload = {
        **base,
        "model": {**base["model"], "variant": "efficientnet_b99"},
    }
    with pytest.raises(ValueError, match="Unknown EfficientNet variant"):
        load_optimize_config(dump(payload))

    payload = {
        **base,
        "model": {
            "architecture": "resnet",
            "variant": "resnet999",
            "num_classes": 2,
            "weights_path": str(weights),
            "mlflow_model_uri": "models:/test_model/1",
        },
    }
    with pytest.raises(ValueError, match="Unknown ResNet variant"):
        load_optimize_config(dump(payload))

    payload = {
        **base,
        "model": {
            "architecture": "yolo",
            "variant": "yolo-not-real",
            "weights_path": str(weights),
            "mlflow_model_uri": "models:/test_model/1",
        },
    }
    with pytest.raises(ValueError, match="Unknown YOLO variant"):
        load_optimize_config(dump(payload))

    payload = {**base, "export": {"formats": ["onnx"], "batch_size": 0}}
    with pytest.raises(ValueError, match="batch_size"):
        load_optimize_config(dump(payload))

    payload = {**base, "export": {"formats": ["onnx"], "opset": 0}}
    with pytest.raises(ValueError, match="opset"):
        load_optimize_config(dump(payload))

    payload = {**base, "export": {"formats": []}}
    with pytest.raises(ValueError, match="non-empty list"):
        load_optimize_config(dump(payload))

    payload = {
        **base,
        "model": {**base["model"], "num_classes": 0},
    }
    with pytest.raises(ValueError, match="num_classes must be > 0"):
        load_optimize_config(dump(payload))

    payload = {
        **base,
        "model": {**base["model"], "weights_path": None},
    }
    loaded_null = load_optimize_config(dump(payload))
    assert loaded_null.model.weights_path is None
    assert loaded_null.model.mlflow_model_uri == "models:/test_model/1"

    # weights_path omitted; MLflow identity still required / retained
    payload = {**base}
    payload["model"] = {k: v for k, v in base["model"].items() if k != "weights_path"}
    loaded_omitted = load_optimize_config(dump(payload))
    assert loaded_omitted.model.weights_path is None
    assert loaded_omitted.model.mlflow_model_uri == "models:/test_model/1"
