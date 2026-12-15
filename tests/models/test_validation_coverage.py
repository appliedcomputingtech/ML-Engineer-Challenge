"""Fill coverage gaps in validate / A/B / detect helpers (mocked, no GPU)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import yaml

from models.ab_test import main as ab_main
from models.mlflow_tracking.search import RunSummary
from models.training.config import DatasetSpec
from models.validate import main as validate_main
from models.validation.ab import primary_metric_for_model_type
from models.validation.ab_config import load_ab_test_config
from models.validation.artifacts import (
    download_export_artifact,
    find_optimize_run_for_model,
    metric_from_optimize_run,
)
from models.validation.config import (
    DetectValidateConfig,
    ValidateEvalConfig,
    ValidateExperimentConfig,
    ValidateModelConfig,
    load_validate_config,
)
from models.validation.detect_eval import (
    _metric_from_results,
    evaluate_detector,
    evaluate_onnx_detector,
    evaluate_pytorch_detector,
)
from models.validation.gates import GateThresholds, evaluate_gates
from models.validation.metrics import MAP50_95, MIN_PER_CLASS_AP50, SIZE_MB, TOP1
from models.validation.pipeline import run_validate
from models.validation.regression_config import load_regression_config
from tests.models.conftest import register_folder_dataset, register_yolo_dataset


def _write_images(root: Path) -> Path:
    from PIL import Image

    for cls in ("a", "b"):
        d = root / cls
        d.mkdir(parents=True)
        Image.new("RGB", (32, 32), color=(10, 20, 30)).save(d / "0.png")
    return root


def test_num_workers_zero_preserved_in_validate_and_ab(
    tmp_path: Path, catalog_db: Path
):
    data_root = _write_images(tmp_path / "images")
    dataset_id = register_folder_dataset(data_root, "workers_folder")
    val_path = tmp_path / "val.yml"
    val_path.write_text(
        yaml.dump(
            {
                "experiment": {"name": "v", "output_dir": str(tmp_path / "vo")},
                "model": {
                    "architecture": "efficientnet",
                    "variant": "efficientnet_b0",
                    "num_classes": 2,
                    "mlflow_model_uri": "models:/x/1",
                },
                "eval": {
                    "dataset": {"dataset_id": dataset_id, "split": "val"},
                    "transforms": {"name": "imagenet_classify", "version": "1"},
                    "num_workers": 0,
                },
            }
        )
    )
    assert load_validate_config(val_path).eval.num_workers == 0

    ab_path = tmp_path / "ab.yml"
    ab_path.write_text(
        yaml.dump(
            {
                "experiment": {"name": "a", "output_dir": str(tmp_path / "ao")},
                "model": {
                    "architecture": "efficientnet",
                    "variant": "efficientnet_b0",
                    "num_classes": 2,
                },
                "baseline": {"mlflow_model_uri": "models:/x/1"},
                "candidate": {"mlflow_model_uri": "models:/x/2"},
                "eval": {
                    "dataset": {"dataset_id": dataset_id, "split": "val"},
                    "transforms": {"name": "imagenet_classify", "version": "1"},
                    "num_workers": 0,
                },
            }
        )
    )
    assert load_ab_test_config(ab_path).eval.num_workers == 0

    reg_path = tmp_path / "reg.yml"
    reg_path.write_text(
        yaml.dump(
            {
                "experiment": {"name": "r", "output_dir": str(tmp_path / "ro")},
                "model": {
                    "architecture": "efficientnet",
                    "variant": "efficientnet_b0",
                    "num_classes": 2,
                },
                "baseline": {"mlflow_model_uri": "models:/x/1"},
                "candidate": {"mlflow_model_uri": "models:/x/2"},
                "eval": {
                    "dataset": {"dataset_id": dataset_id, "split": "val"},
                    "transforms": {"name": "imagenet_classify", "version": "1"},
                    "num_workers": 0,
                },
            }
        )
    )
    assert load_regression_config(reg_path).eval.num_workers == 0


def test_primary_metric_for_model_type():
    assert primary_metric_for_model_type("classification") == TOP1
    assert primary_metric_for_model_type("detection") == MAP50_95
    with pytest.raises(ValueError, match="Unsupported"):
        primary_metric_for_model_type("diffusion")


def test_metric_from_results_helpers():
    assert _metric_from_results(SimpleNamespace(box=None), "map") is None
    box = SimpleNamespace(map50="bad", map=0.42, mp=None, precision="x")
    results = SimpleNamespace(box=box)
    assert _metric_from_results(results, "map50") is None
    assert _metric_from_results(results, "map") == pytest.approx(0.42)
    assert _metric_from_results(results, "mp", "precision") is None


def test_evaluate_detector_mocked(tmp_path: Path):
    yaml_path = tmp_path / "data.yaml"
    yaml_path.write_text("path: .\ntrain: images\nval: images\nnames: {0: a}\n")
    config = DetectValidateConfig(
        experiment=ValidateExperimentConfig(
            name="d", output_dir=str(tmp_path / "o"), device="cpu"
        ),
        model=ValidateModelConfig(
            architecture="yolo",
            variant="yolov8n",
            mlflow_model_uri="models:/y/1",
        ),
        eval=ValidateEvalConfig(
            dataset=DatasetSpec(name="image_folder", root=None, split="val"),
            image_size=64,
            batch_size=1,
            num_workers=0,
            yolo_data_yaml=str(yaml_path),
        ),
    )
    box = SimpleNamespace(
        map50=0.5,
        map=0.4,
        mp=0.6,
        mr=0.7,
        ap50=[0.3, 0.8],
    )
    fake_model = MagicMock()
    fake_model.val.return_value = SimpleNamespace(box=box)

    with (
        patch(
            "models.validation.detect_eval.resolve_yolo_device",
            return_value="cpu",
        ),
        patch(
            "models.validation.detect_eval.YoloModel",
            return_value=fake_model,
        ),
    ):
        metrics = evaluate_detector(config, tmp_path / "best.pt")
        assert evaluate_pytorch_detector(config, tmp_path / "best.pt")[MAP50_95] == 0.4
        assert evaluate_onnx_detector(config, tmp_path / "model.onnx")["map50"] == 0.5

    assert metrics[MAP50_95] == pytest.approx(0.4)
    assert metrics[MIN_PER_CLASS_AP50] == pytest.approx(0.3)

    with pytest.raises(ValueError, match="yolo_data_yaml"):
        bad = DetectValidateConfig(
            experiment=config.experiment,
            model=config.model,
            eval=ValidateEvalConfig(
                dataset=config.eval.dataset,
                yolo_data_yaml=None,
            ),
        )
        evaluate_detector(bad, tmp_path / "best.pt")


def test_evaluate_detector_handles_bad_ap50(tmp_path: Path):
    yaml_path = tmp_path / "data.yaml"
    yaml_path.write_text("names: {0: a}\n")
    config = DetectValidateConfig(
        experiment=ValidateExperimentConfig(
            name="d", output_dir=str(tmp_path), device="cpu"
        ),
        model=ValidateModelConfig(
            architecture="yolo", variant="yolov8n", mlflow_model_uri="models:/y/1"
        ),
        eval=ValidateEvalConfig(
            dataset=DatasetSpec(name="image_folder", root=None, split="val"),
            yolo_data_yaml=str(yaml_path),
        ),
    )
    box = SimpleNamespace(map50=None, map=None, mp=None, mr=None, ap50=object())
    fake_model = MagicMock()
    fake_model.val.return_value = SimpleNamespace(box=box)
    with (
        patch(
            "models.validation.detect_eval.resolve_yolo_device",
            return_value="cpu",
        ),
        patch(
            "models.validation.detect_eval.YoloModel",
            return_value=fake_model,
        ),
    ):
        metrics = evaluate_detector(config, tmp_path / "w.pt")
    assert metrics[MAP50_95] == 0.0
    assert MIN_PER_CLASS_AP50 not in metrics


def test_artifacts_helpers(tmp_path: Path, mlflow_env: Path):
    matching = RunSummary(
        run_id="r1",
        experiment_id="e",
        run_name="opt",
        status="FINISHED",
        metrics={f"model_onnx__{SIZE_MB}": 3.5, SIZE_MB: 9.0},
        params={"mlflow_model_uri": "models:/old/1"},
        tags={"candidate_model_uri": "models:/demo/2"},
    )
    other = RunSummary(
        run_id="r0",
        experiment_id="e",
        run_name=None,
        status="FINISHED",
        metrics={},
        params={},
        tags={},
    )
    with patch(
        "models.validation.artifacts.search_runs_by_stage",
        return_value=[other, matching],
    ):
        found = find_optimize_run_for_model("models:/demo/2")
        assert found is not None and found.run_id == "r1"
        assert find_optimize_run_for_model("models:/missing/1") is None

    assert metric_from_optimize_run(matching, stem="model_onnx", key=SIZE_MB) == 3.5
    bare = RunSummary(
        run_id="r2",
        experiment_id="e",
        run_name=None,
        status="FINISHED",
        metrics={SIZE_MB: 1.25},
        params={},
        tags={},
    )
    assert metric_from_optimize_run(bare, stem="model_onnx", key=SIZE_MB) == 1.25
    assert metric_from_optimize_run(bare, stem="other", key=SIZE_MB) is None

    export_root = tmp_path / "opt"
    export_root.mkdir(parents=True)
    (export_root / "model.onnx").write_bytes(b"onnx")
    with patch(
        "models.validation.artifacts.download_model_artifacts",
        return_value=export_root,
    ):
        path = download_export_artifact("opt", "model.onnx", dst_dir=tmp_path / "dst")
    assert path.is_file()

    flat = tmp_path / "flat"
    flat.mkdir()
    nested = flat / "deep"
    nested.mkdir()
    (nested / "model_int8.onnx").write_bytes(b"i8")
    with patch(
        "models.validation.artifacts.download_model_artifacts",
        return_value=flat,
    ):
        path = download_export_artifact(
            "opt2", "model_int8.onnx", dst_dir=tmp_path / "dst2"
        )
    assert path.name == "model_int8.onnx"

    empty = tmp_path / "empty"
    empty.mkdir()
    with (
        patch(
            "models.validation.artifacts.download_model_artifacts",
            return_value=empty,
        ),
        pytest.raises(FileNotFoundError, match="Export artifact"),
    ):
        download_export_artifact("opt3", "missing.onnx", dst_dir=tmp_path / "dst3")


def test_gates_missing_metric_and_max_failures():
    result = evaluate_gates(
        {"top1": 0.9},
        GateThresholds(min_macro_f1=0.5, max_log_loss=0.1),
    )
    assert not result.passed
    assert any("missing" in f for f in result.failures)
    assert any("log_loss" in f or "macro_f1" in f for f in result.failures)

    over = evaluate_gates(
        {"top1": 0.9, "log_loss": 0.5, "macro_f1": 0.8},
        GateThresholds(max_log_loss=0.1),
    )
    assert not over.passed
    assert any("log_loss" in f and ">" in f for f in over.failures)


def test_mlflow_tracking_lazy_getattr():
    import models.mlflow_tracking as pkg

    assert callable(pkg.configure_mlflow)
    assert callable(pkg.start_run)
    assert callable(pkg.log_ab_test_run)
    assert callable(pkg.search_runs_by_stage)
    assert callable(pkg.resolve_optimize_checkpoint)
    assert callable(pkg.register_checkpoint)
    with pytest.raises(AttributeError):
        _ = pkg.definitely_missing_attr


def test_run_classify_export_scoring(tmp_path: Path):
    from models.validation.config import (
        ClassifyValidateConfig,
        ValidateEvalConfig,
        ValidateExperimentConfig,
        ValidateModelConfig,
    )
    from models.validation.pipeline import _run_classify

    config = ClassifyValidateConfig(
        experiment=ValidateExperimentConfig(
            name="c", output_dir=str(tmp_path), device="cpu"
        ),
        model=ValidateModelConfig(
            architecture="efficientnet",
            variant="efficientnet_b0",
            num_classes=2,
            mlflow_model_uri="models:/c/1",
        ),
        eval=ValidateEvalConfig(
            dataset=DatasetSpec(name="image_folder", root=str(tmp_path), split="val"),
            num_workers=0,
        ),
        artifacts=["pytorch", "onnx"],
    )
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"pt")
    onnx_file = tmp_path / "model.onnx"
    onnx_file.write_bytes(b"onnx")
    optimize_run = SimpleNamespace(
        run_id="opt1",
        metrics={f"model_onnx__{SIZE_MB}": 2.0, "model_onnx__latency_ms_cpu": 5.0},
    )

    with (
        patch(
            "models.validation.pipeline.build_eval_loader",
            return_value=MagicMock(),
        ),
        patch(
            "models.validation.pipeline.load_classifier_from_checkpoint",
            return_value=MagicMock(),
        ),
        patch(
            "models.validation.pipeline.collect_pytorch_logits_and_embeddings",
            return_value=(MagicMock(), MagicMock(), None),
        ),
        patch(
            "models.validation.pipeline.compute_classification_metrics",
            return_value={TOP1: 0.8, "macro_f1": 0.7},
        ),
        patch(
            "models.validation.pipeline.evaluate_onnx_classifier",
            return_value={TOP1: 0.75, "macro_f1": 0.65},
        ),
        patch(
            "models.validation.pipeline.find_optimize_run_for_model",
            return_value=optimize_run,
        ),
        patch(
            "models.validation.pipeline.download_export_artifact",
            return_value=onnx_file,
        ),
    ):
        metrics, drops, runtime, _embeddings = _run_classify(
            config,
            weights,
            model_uri="models:/c/1",
            settings=None,
            work_dir=tmp_path / "work",
        )

    assert set(metrics) == {"pytorch", "onnx"}
    assert drops["top1_drop"] == pytest.approx(0.05)
    assert runtime[SIZE_MB] == 2.0

    with (
        patch(
            "models.validation.pipeline.build_eval_loader",
            return_value=MagicMock(),
        ),
        patch(
            "models.validation.pipeline.load_classifier_from_checkpoint",
            return_value=MagicMock(),
        ),
        patch(
            "models.validation.pipeline.collect_pytorch_logits_and_embeddings",
            return_value=(MagicMock(), MagicMock(), None),
        ),
        patch(
            "models.validation.pipeline.compute_classification_metrics",
            return_value={TOP1: 0.8, "macro_f1": 0.7},
        ),
        pytest.raises(FileNotFoundError, match="model_uri"),
    ):
        _run_classify(
            config,
            weights,
            model_uri=None,
            settings=None,
            work_dir=tmp_path / "work2",
        )

    with (
        patch(
            "models.validation.pipeline.build_eval_loader",
            return_value=MagicMock(),
        ),
        patch(
            "models.validation.pipeline.load_classifier_from_checkpoint",
            return_value=MagicMock(),
        ),
        patch(
            "models.validation.pipeline.collect_pytorch_logits_and_embeddings",
            return_value=(MagicMock(), MagicMock(), None),
        ),
        patch(
            "models.validation.pipeline.compute_classification_metrics",
            return_value={TOP1: 0.8, "macro_f1": 0.7},
        ),
        patch(
            "models.validation.pipeline.find_optimize_run_for_model",
            return_value=None,
        ),
        pytest.raises(FileNotFoundError, match="No optimize run"),
    ):
        _run_classify(
            config,
            weights,
            model_uri="models:/c/1",
            settings=None,
            work_dir=tmp_path / "work3",
        )


def test_run_validate_detection_branch(tmp_path: Path, mlflow_env: Path):
    from models.mlflow_tracking.resolve import ResolvedCheckpoint

    config = DetectValidateConfig(
        experiment=ValidateExperimentConfig(
            name="det", output_dir=str(tmp_path / "out"), device="cpu"
        ),
        model=ValidateModelConfig(
            architecture="yolo",
            variant="yolov8n",
            mlflow_model_uri="models:/yolo/1",
        ),
        eval=ValidateEvalConfig(
            dataset=DatasetSpec(name="image_folder", root=None, split="val"),
            yolo_data_yaml=str(tmp_path / "data.yaml"),
            num_workers=0,
        ),
        artifacts=["pytorch"],
        gates=GateThresholds(min_map50_95=0.0),
        promote_production_ready=False,
        source_path=None,
    )
    (tmp_path / "data.yaml").write_text("names: {0: a}\n")
    resolved = ResolvedCheckpoint(
        weights_path=str(tmp_path / "best.pt"),
        source="mlflow",
        model_uri="models:/yolo/1",
        registered_name="yolo",
        version="1",
        source_run_id="src",
    )
    (tmp_path / "best.pt").write_bytes(b"pt")

    with (
        patch(
            "models.validation.pipeline.resolve_optimize_checkpoint",
            return_value=resolved,
        ),
        patch(
            "models.validation.pipeline.evaluate_pytorch_detector",
            return_value={
                MAP50_95: 0.5,
                "map50": 0.6,
                "precision": 0.5,
                "recall": 0.5,
            },
        ),
        patch(
            "models.validation.pipeline.log_validate_run",
            return_value=SimpleNamespace(run_id="vr1"),
        ),
    ):
        summary = run_validate(config)

    assert summary["validation_passed"] == 1
    assert summary["mlflow_run_id"] == "vr1"
    assert "pytorch" in summary["artifacts_scored"]


def test_run_validate_promote_fails_hard_when_catalog_misses(
    tmp_path: Path, mlflow_env: Path
):
    from models.mlflow_tracking.resolve import ResolvedCheckpoint

    config = DetectValidateConfig(
        experiment=ValidateExperimentConfig(
            name="det", output_dir=str(tmp_path / "out"), device="cpu"
        ),
        model=ValidateModelConfig(
            architecture="yolo",
            variant="yolov8n",
            mlflow_model_uri="models:/yolo/1",
        ),
        eval=ValidateEvalConfig(
            dataset=DatasetSpec(name="image_folder", root=None, split="val"),
            yolo_data_yaml=str(tmp_path / "data.yaml"),
            num_workers=0,
        ),
        artifacts=["pytorch"],
        gates=GateThresholds(min_map50_95=0.0),
        promote_production_ready=True,
        source_path=None,
    )
    (tmp_path / "data.yaml").write_text("names: {0: a}\n")
    resolved = ResolvedCheckpoint(
        weights_path=str(tmp_path / "best.pt"),
        source="mlflow",
        model_uri="models:/yolo/1",
        registered_name="yolo",
        version="1",
        source_run_id="src",
        model_id="11111111-1111-1111-1111-111111111111",
    )
    (tmp_path / "best.pt").write_bytes(b"pt")

    with (
        patch(
            "models.validation.pipeline.resolve_optimize_checkpoint",
            return_value=resolved,
        ),
        patch(
            "models.validation.pipeline.evaluate_pytorch_detector",
            return_value={
                MAP50_95: 0.5,
                "map50": 0.6,
                "precision": 0.5,
                "recall": 0.5,
            },
        ),
        patch(
            "models.validation.pipeline.log_validate_run",
            return_value=SimpleNamespace(run_id="vr1"),
        ),
        patch(
            "models.db.catalog_models.promote_production_ready",
            return_value=None,
        ),
    ):
        with pytest.raises(RuntimeError, match="catalog DB disabled"):
            run_validate(config)


def test_run_validate_promotes_with_model_id_only(
    tmp_path: Path, mlflow_env: Path
):
    from models.db.catalog_models import PromoteResult
    from models.mlflow_tracking.resolve import ResolvedCheckpoint

    config = DetectValidateConfig(
        experiment=ValidateExperimentConfig(
            name="det", output_dir=str(tmp_path / "out"), device="cpu"
        ),
        model=ValidateModelConfig(
            architecture="yolo",
            variant="yolov8n",
            mlflow_model_uri="models:/yolo/1",
        ),
        eval=ValidateEvalConfig(
            dataset=DatasetSpec(name="image_folder", root=None, split="val"),
            yolo_data_yaml=str(tmp_path / "data.yaml"),
            num_workers=0,
        ),
        artifacts=["pytorch"],
        gates=GateThresholds(min_map50_95=0.0),
        promote_production_ready=True,
        source_path=None,
    )
    (tmp_path / "data.yaml").write_text("names: {0: a}\n")
    model_id = "22222222-2222-2222-2222-222222222222"
    resolved = ResolvedCheckpoint(
        weights_path=str(tmp_path / "best.pt"),
        source="catalog",
        model_uri="catalog:yolo/22222222",
        registered_name="yolo",
        version=None,
        source_run_id=None,
        model_id=model_id,
    )
    (tmp_path / "best.pt").write_bytes(b"pt")
    promoted = PromoteResult(
        model_id=model_id, name="yolo", alias="production_ready"
    )

    with (
        patch(
            "models.validation.pipeline.resolve_optimize_checkpoint",
            return_value=resolved,
        ),
        patch(
            "models.validation.pipeline.evaluate_pytorch_detector",
            return_value={
                MAP50_95: 0.5,
                "map50": 0.6,
                "precision": 0.5,
                "recall": 0.5,
            },
        ),
        patch(
            "models.validation.pipeline.log_validate_run",
            return_value=SimpleNamespace(run_id="vr1"),
        ),
        patch(
            "models.db.catalog_models.promote_production_ready",
            return_value=promoted,
        ) as promote_mock,
    ):
        summary = run_validate(config)

    assert summary["production_ready_uri"] == "catalog:yolo/production_ready"
    assert summary["model_id"] == model_id
    promote_mock.assert_called_once()
    assert promote_mock.call_args.kwargs["model_id"] == model_id


def test_ab_cli_promoted_and_challenger_wins(tmp_path: Path, catalog_db: Path):
    data_root = _write_images(tmp_path / "images")
    dataset_id = register_folder_dataset(data_root, "ab_cli_folder")
    cfg = tmp_path / "ab.yml"
    cfg.write_text(
        yaml.dump(
            {
                "experiment": {"name": "x", "output_dir": str(tmp_path / "o")},
                "model": {
                    "architecture": "efficientnet",
                    "variant": "efficientnet_b0",
                    "num_classes": 2,
                },
                "baseline": {"mlflow_model_uri": "models:/x/1"},
                "candidate": {"mlflow_model_uri": "models:/x/2"},
                "eval": {
                    "dataset": {"dataset_id": dataset_id, "split": "val"},
                    "transforms": {"name": "imagenet_classify", "version": "1"},
                    "num_workers": 0,
                },
            }
        )
    )
    with patch(
        "models.ab_test.run_ab_test",
        return_value={
            "promoted": True,
            "production_ready_uri": "catalog:x/production_ready",
            "challenger_wins": True,
            "decision": {"reasons": []},
        },
    ):
        assert ab_main(["--config", str(cfg), "--allow-dirty"]) == 0

    with patch(
        "models.ab_test.run_ab_test",
        return_value={
            "promoted": False,
            "challenger_wins": True,
            "decision": {"reasons": []},
        },
    ):
        assert ab_main(["--config", str(cfg), "--allow-dirty"]) == 0


def test_validate_cli_promote_disabled_message(tmp_path: Path, catalog_db: Path):
    data_root = _write_images(tmp_path / "images")
    dataset_id = register_folder_dataset(data_root, "val_cli_folder")
    cfg = tmp_path / "v.yml"
    cfg.write_text(
        yaml.dump(
            {
                "experiment": {"name": "x", "output_dir": str(tmp_path / "o")},
                "model": {
                    "architecture": "efficientnet",
                    "variant": "efficientnet_b0",
                    "num_classes": 2,
                    "mlflow_model_uri": "models:/x/1",
                },
                "eval": {
                    "dataset": {"dataset_id": dataset_id, "split": "val"},
                    "transforms": {"name": "imagenet_classify", "version": "1"},
                    "num_workers": 0,
                },
                "promote_production_ready": False,
            }
        )
    )
    with patch(
        "models.validate.run_validate",
        return_value={
            "validation_passed": 1,
            "gates": {"failures": []},
        },
    ):
        assert validate_main(["--config", str(cfg), "--allow-dirty"]) == 0


def test_ab_detect_config_and_pipeline_mocked(tmp_path: Path, catalog_db: Path):
    from models.mlflow_tracking.resolve import ResolvedCheckpoint
    from models.validation.ab_pipeline import run_ab_test

    yolo_root = tmp_path / "yolo_ds"
    yolo_root.mkdir()
    data_yaml = yolo_root / "data.yaml"
    data_yaml.write_text("names: {0: a}\n")
    dataset_id = register_yolo_dataset(yolo_root, "ab_yolo")
    cfg_path = tmp_path / "ab_det.yml"
    cfg_path.write_text(
        yaml.dump(
            {
                "experiment": {
                    "name": "det_ab",
                    "output_dir": str(tmp_path / "out"),
                    "device": "cpu",
                },
                "model": {"architecture": "yolo", "variant": "yolov8n"},
                "baseline": {"mlflow_model_uri": "models:/y/1"},
                "candidate": {"mlflow_model_uri": "models:/y/2"},
                "eval": {
                    "dataset": {"dataset_id": dataset_id, "split": "val"},
                    "num_workers": 0,
                },
                "promote": False,
            }
        )
    )
    config = load_ab_test_config(cfg_path)
    assert config.is_detection
    assert config.eval.num_workers == 0

    base = ResolvedCheckpoint(
        weights_path=str(tmp_path / "b.pt"),
        source="mlflow",
        model_uri="models:/y/1",
        registered_name="y",
        version="1",
        source_run_id="s1",
    )
    cand = ResolvedCheckpoint(
        weights_path=str(tmp_path / "c.pt"),
        source="mlflow",
        model_uri="models:/y/2",
        registered_name="y",
        version="2",
        source_run_id="s2",
    )
    (tmp_path / "b.pt").write_bytes(b"b")
    (tmp_path / "c.pt").write_bytes(b"c")

    metrics = {
        MAP50_95: 0.4,
        "map50": 0.5,
        "precision": 0.5,
        "recall": 0.5,
    }
    with (
        patch(
            "models.validation.ab_pipeline.resolve_optimize_checkpoint",
            side_effect=[base, cand],
        ),
        patch(
            "models.validation.ab_pipeline.evaluate_pytorch_detector",
            return_value=metrics,
        ),
        patch(
            "models.validation.ab_pipeline.log_ab_test_run",
            return_value=SimpleNamespace(run_id="ab1"),
        ),
    ):
        summary = run_ab_test(config)

    assert summary["mlflow_run_id"] == "ab1"
    assert summary["challenger_wins"] is False  # scalar pvalue placeholder
    assert summary["pvalue_primary"] == 1.0


def test_ab_promotes_with_model_id_only(
    tmp_path: Path, mlflow_env: Path, catalog_db: Path
):
    from models.db.catalog_models import PromoteResult
    from models.mlflow_tracking.resolve import ResolvedCheckpoint
    from models.validation.ab import ABDecision
    from models.validation.ab_pipeline import run_ab_test

    data_root = _write_images(tmp_path / "images")
    dataset_id = register_folder_dataset(data_root, "ab_promote_folder")
    cfg_path = tmp_path / "ab_mid.yml"
    cfg_path.write_text(
        yaml.dump(
            {
                "experiment": {
                    "name": "cls_ab",
                    "output_dir": str(tmp_path / "out"),
                    "device": "cpu",
                },
                "model": {
                    "architecture": "efficientnet",
                    "variant": "efficientnet_b0",
                    "num_classes": 2,
                },
                "baseline": {"mlflow_model_uri": "models:/y/1"},
                "candidate": {"model_id": "33333333-3333-3333-3333-333333333333"},
                "eval": {
                    "dataset": {"dataset_id": dataset_id, "split": "val"},
                    "transforms": {"name": "imagenet_classify", "version": "1"},
                    "num_workers": 0,
                },
                "promote": True,
            }
        )
    )
    config = load_ab_test_config(cfg_path)
    model_id = "33333333-3333-3333-3333-333333333333"
    base = ResolvedCheckpoint(
        weights_path=str(tmp_path / "b.pt"),
        source="mlflow",
        model_uri="models:/y/1",
        registered_name="y",
        version="1",
        source_run_id="s1",
    )
    cand = ResolvedCheckpoint(
        weights_path=str(tmp_path / "c.pt"),
        source="catalog",
        model_uri="catalog:y/33333333",
        registered_name="y",
        version=None,
        source_run_id=None,
        model_id=model_id,
    )
    (tmp_path / "b.pt").write_bytes(b"b")
    (tmp_path / "c.pt").write_bytes(b"c")
    decision = ABDecision(
        challenger_wins=True,
        primary_metric=TOP1,
        baseline_primary=0.3,
        candidate_primary=0.9,
        delta_primary=0.6,
        pvalue_primary=0.01,
        alpha=0.05,
        gates_passed=True,
        gate_failures=[],
        reasons=["ok"],
    )
    scored = {
        "baseline_metrics": {TOP1: 0.3, "top5": 0.5, "macro_f1": 0.3},
        "candidate_metrics": {TOP1: 0.9, "top5": 0.95, "macro_f1": 0.9},
        "mcnemar": None,
        "macro_f1_bootstrap": None,
        "decision": decision,
        "pvalue_primary": 0.01,
        "primary_metric": TOP1,
    }
    promoted = PromoteResult(
        model_id=model_id, name="y", alias="production_ready"
    )

    with (
        patch(
            "models.validation.ab_pipeline.resolve_optimize_checkpoint",
            side_effect=[base, cand],
        ),
        patch(
            "models.validation.ab_pipeline._run_classify_ab",
            return_value=scored,
        ),
        patch(
            "models.validation.ab_pipeline.log_ab_test_run",
            return_value=SimpleNamespace(run_id="ab2"),
        ),
        patch(
            "models.db.catalog_models.promote_production_ready",
            return_value=promoted,
        ) as promote_mock,
    ):
        summary = run_ab_test(config)

    assert summary["promoted"] is True
    assert summary["model_id"] == model_id
    promote_mock.assert_called_once()
    assert promote_mock.call_args.kwargs["model_id"] == model_id
