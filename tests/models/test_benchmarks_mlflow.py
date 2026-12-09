"""Benchmarks report discovery via MLflow optimize runs."""

from __future__ import annotations

import json
from pathlib import Path

from models.mlflow_tracking.lineage import STAGE_OPTIMIZE
from models.mlflow_tracking.search import search_runs_by_stage
from models.mlflow_tracking.stage_runs import (
    OptimizeRunSpec,
    flatten_export_file_latency_errors,
    flatten_export_file_metrics,
    log_optimize_run,
)
from models.optimization.report import (
    collect_rows,
    metric_stem_to_artifact,
    rows_from_optimize_run,
    write_benchmark_report,
)


def _log_optimize(
    *,
    experiment_name: str,
    export_dir: Path | None,
    files: dict,
    model_uri: str = "models:/demo/1",
    architecture: str = "efficientnet",
    variant: str = "efficientnet_b0",
    model_type: str = "classification",
) -> str:
    export_metrics = {"files": files}
    params: dict[str, str] = {
        "experiment": experiment_name,
        "architecture": architecture,
        "variant": variant,
        "image_size": "224",
        "batch_size": "1",
        "mlflow_model_uri": model_uri,
    }
    if export_dir is not None:
        params["export_dir"] = str(export_dir.resolve())
    params.update(flatten_export_file_latency_errors(export_metrics))
    result = log_optimize_run(
        OptimizeRunSpec(
            experiment_name=experiment_name,
            model_type=model_type,
            architecture=architecture,
            variant=variant,
            params=params,
            metrics=flatten_export_file_metrics(export_metrics),
            candidate_model_uri=model_uri,
        )
    )
    return result.run_id


def test_search_runs_by_stage_optimize(mlflow_env: Path):
    _log_optimize(
        experiment_name="search_opt",
        export_dir=None,
        files={"model.onnx": {"size_mb": 1.5, "latency_ms_cpu": 3.0}},
    )
    runs = search_runs_by_stage(STAGE_OPTIMIZE)
    assert len(runs) == 1
    assert runs[0].tags["stage"] == "optimize"
    assert "model_onnx__size_mb" in runs[0].metrics


def test_rows_from_optimize_run_roundtrip(mlflow_env: Path):
    export_dir = mlflow_env / "artifacts" / "roundtrip" / "export"
    export_dir.mkdir(parents=True)
    err = "gpu: CUDAExecutionProvider is not available in onnxruntime"
    run_id = _log_optimize(
        experiment_name="roundtrip_opt",
        export_dir=export_dir,
        files={
            "model.onnx": {
                "size_mb": 2.0,
                "latency_ms_cpu": 4.0,
                "latency_error": err,
            },
            "model_fp16.engine": {"size_mb": 1.0, "latency_ms_gpu": 0.5},
        },
        model_uri="models:/roundtrip/1",
    )
    run = search_runs_by_stage(STAGE_OPTIMIZE)[0]
    rows = rows_from_optimize_run(run)
    assert len(rows) == 2
    by_artifact = {row.artifact: row for row in rows}
    assert by_artifact["model.onnx"].size_mb == 2.0
    assert by_artifact["model.onnx"].latency_ms_cpu == 4.0
    assert by_artifact["model.onnx"].latency_error == err
    assert by_artifact["model_fp16.engine"].latency_ms_gpu == 0.5
    assert by_artifact["model_fp16.engine"].latency_error is None
    assert by_artifact["model.onnx"].run_id == run_id
    assert by_artifact["model.onnx"].model_uri == "models:/roundtrip/1"
    assert by_artifact["model.onnx"].source == "mlflow"
    assert by_artifact["model.onnx"].export_dir == str(export_dir.resolve())
    assert by_artifact["model.onnx"].model_type == "efficientnet"


def test_collect_rows_from_mlflow(mlflow_env: Path):
    _log_optimize(
        experiment_name="mlflow_a",
        export_dir=None,
        files={"model.onnx": {"size_mb": 3.0, "latency_ms_cpu": 5.0}},
        model_uri="models:/a/1",
    )
    _log_optimize(
        experiment_name="mlflow_b",
        export_dir=None,
        files={"model.onnx": {"size_mb": 4.0, "latency_ms_cpu": 6.0}},
        model_uri="models:/b/1",
        architecture="resnet",
        variant="resnet50",
    )
    rows = collect_rows()
    assert len(rows) == 2
    by_exp = {row.experiment: row for row in rows}
    assert by_exp["mlflow_a"].model_type == "efficientnet"
    assert by_exp["mlflow_b"].model_type == "resnet"
    assert all(row.source == "mlflow" for row in rows)
    assert all(row.run_id for row in rows)


def test_collect_rows_ignores_disk_exports(mlflow_env: Path, tmp_path: Path):
    export_dir = tmp_path / "disk_only" / "export"
    export_dir.mkdir(parents=True)
    (export_dir / "export_metrics.json").write_text(
        json.dumps(
            {
                "files": {
                    "model.onnx": {"size_mb": 7.0, "latency_ms_cpu": 11.0},
                }
            }
        )
    )
    rows = collect_rows()
    assert rows == []


def test_collect_rows_newest_wins_same_export_dir(mlflow_env: Path, tmp_path: Path):
    shared = tmp_path / "shared" / "export"
    shared.mkdir(parents=True)
    old_id = _log_optimize(
        experiment_name="shared_opt",
        export_dir=shared,
        files={"model.onnx": {"size_mb": 9.0, "latency_ms_cpu": 20.0}},
        model_uri="models:/shared/old",
    )
    new_id = _log_optimize(
        experiment_name="shared_opt",
        export_dir=shared,
        files={"model.onnx": {"size_mb": 8.0, "latency_ms_cpu": 15.0}},
        model_uri="models:/shared/new",
    )
    rows = collect_rows()
    assert len(rows) == 1
    assert rows[0].run_id == new_id
    assert rows[0].run_id != old_id
    assert rows[0].size_mb == 8.0
    assert rows[0].latency_ms_cpu == 15.0
    assert rows[0].model_uri == "models:/shared/new"


def test_write_benchmark_report_includes_mlflow_count(mlflow_env: Path, tmp_path: Path):
    _log_optimize(
        experiment_name="report_opt",
        export_dir=None,
        files={"model.onnx": {"size_mb": 2.5, "latency_ms_cpu": 3.5}},
    )
    out = tmp_path / "benchmarks"
    result = write_benchmark_report(output_dir=out)
    assert result["mlflow_optimize_runs"] == 1
    assert result["rows"] == 1
    summary = json.loads((out / "summary.json").read_text())
    assert summary["mlflow_optimize_runs"] == 1
    assert "artifacts_root" not in summary
    assert summary["rows"][0]["run_id"]
    assert summary["rows"][0]["model_type"] == "efficientnet"
    assert "run_id" in (out / "comparison.md").read_text()


def test_flatten_stem_inverse_matches_logging():
    files = {
        "model.onnx": {"size_mb": 1.0},
        "model_int8.onnx": {"size_mb": 0.5},
        "model_fp16.engine": {"size_mb": 0.4},
    }
    flat = flatten_export_file_metrics({"files": files})
    for name in files:
        stem = name.replace(".", "_")
        assert metric_stem_to_artifact(stem) == name
        assert f"{stem}__size_mb" in flat


def test_flatten_export_file_latency_errors():
    files = {
        "model.onnx": {
            "size_mb": 1.0,
            "latency_error": "gpu: CUDAExecutionProvider is not available",
        },
        "model_fp16.engine": {"size_mb": 0.4, "latency_ms_gpu": 1.0},
    }
    errors = flatten_export_file_latency_errors({"files": files})
    assert errors == {
        "model_onnx__latency_error": "gpu: CUDAExecutionProvider is not available"
    }


def test_flatten_export_file_latency_errors_truncates():
    long_err = "x" * 600
    errors = flatten_export_file_latency_errors(
        {"files": {"model.onnx": {"latency_error": long_err}}}
    )
    assert len(errors["model_onnx__latency_error"]) == 500
    assert errors["model_onnx__latency_error"].endswith("...")
