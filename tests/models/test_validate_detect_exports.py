"""Detection validate must score ONNX exports and populate map50_95_drop."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from models.training.config import DatasetSpec
from models.validation.config import (
    DetectValidateConfig,
    ValidateEvalConfig,
    ValidateExperimentConfig,
    ValidateModelConfig,
)
from models.validation.gates import GateThresholds
from models.validation.metrics import MAP50_95, MAP50_95_DROP, SIZE_MB
from models.validation.pipeline import _run_detect


def _detect_config(*, artifacts: list[str]) -> DetectValidateConfig:
    return DetectValidateConfig(
        experiment=ValidateExperimentConfig(
            name="det_val",
            output_dir="/tmp/det_val",
            device="cpu",
        ),
        model=ValidateModelConfig(
            architecture="yolo",
            variant="yolov8n",
            mlflow_model_name="yolo_demo",
        ),
        eval=ValidateEvalConfig(
            dataset=DatasetSpec(name="image_folder", root=None, split="val"),
            image_size=640,
            batch_size=2,
            num_workers=0,
            yolo_data_yaml="datasets/coco_sample/data.yaml",
        ),
        artifacts=artifacts,
        gates=GateThresholds(),
    )


def test_run_detect_scores_onnx_and_computes_drop(tmp_path: Path):
    config = _detect_config(artifacts=["pytorch", "onnx"])
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"pt")
    onnx_file = tmp_path / "model.onnx"
    onnx_file.write_bytes(b"onnx")

    optimize_run = SimpleNamespace(
        run_id="opt123",
        metrics={f"model_onnx__{SIZE_MB}": 1.5},
    )

    def fake_eval(_config, path):
        path = Path(path)
        if path.suffix == ".pt":
            return {MAP50_95: 0.50, "map50": 0.6, "precision": 0.5, "recall": 0.4}
        return {MAP50_95: 0.45, "map50": 0.55, "precision": 0.5, "recall": 0.4}

    with (
        patch(
            "models.validation.pipeline.evaluate_pytorch_detector",
            side_effect=fake_eval,
        ),
        patch(
            "models.validation.pipeline.evaluate_onnx_detector",
            side_effect=fake_eval,
        ),
        patch(
            "models.validation.pipeline.find_optimize_run_for_model",
            return_value=optimize_run,
        ),
        patch(
            "models.validation.pipeline.download_export_artifact",
            return_value=onnx_file,
        ) as download,
    ):
        metrics, drops, runtime = _run_detect(
            config,
            weights,
            model_uri="models:/yolo_demo/2",
            settings=None,
            work_dir=tmp_path / "work",
        )

    download.assert_called_once()
    assert set(metrics) == {"pytorch", "onnx"}
    assert drops[MAP50_95_DROP] == pytest.approx(0.05)
    assert drops[f"onnx_{MAP50_95_DROP}"] == pytest.approx(0.05)
    assert runtime[SIZE_MB] == 1.5


def test_run_detect_pytorch_only_skips_exports(tmp_path: Path):
    config = _detect_config(artifacts=["pytorch"])
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"pt")

    with (
        patch(
            "models.validation.pipeline.evaluate_pytorch_detector",
            return_value={MAP50_95: 0.4},
        ) as pytorch,
        patch(
            "models.validation.pipeline.find_optimize_run_for_model"
        ) as find_opt,
    ):
        metrics, drops, runtime = _run_detect(
            config,
            weights,
            model_uri="models:/yolo_demo/1",
            settings=None,
            work_dir=tmp_path / "work",
        )

    pytorch.assert_called_once()
    find_opt.assert_not_called()
    assert list(metrics) == ["pytorch"]
    assert drops == {}
    assert runtime == {}
