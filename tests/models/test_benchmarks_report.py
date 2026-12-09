"""Tests for aggregating MLflow optimize metrics into benchmarks/ reports."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from models.benchmarks_report import main, parse_args
from models.optimization.report import (
    BenchmarkRow,
    metric_stem_to_artifact,
    render_markdown,
    write_benchmark_report,
)


def test_metric_stem_to_artifact():
    assert metric_stem_to_artifact("model_onnx") == "model.onnx"
    assert metric_stem_to_artifact("model_int8_onnx") == "model_int8.onnx"
    assert metric_stem_to_artifact("model_fp16_engine") == "model_fp16.engine"


def test_write_benchmark_report_empty(tmp_path: Path, mlflow_env: Path):
    out = tmp_path / "benchmarks"
    result = write_benchmark_report(output_dir=out)
    assert result["mlflow_optimize_runs"] == 0
    assert result["rows"] == 0
    assert (out / "summary.json").exists()
    assert (out / "comparison.md").exists()
    assert (out / "comparison.csv").exists()
    markdown = (out / "comparison.md").read_text()
    assert "No export metrics were found in MLflow optimize runs." in markdown
    summary = json.loads((out / "summary.json").read_text())
    assert "artifacts_root" not in summary
    assert summary["mlflow_optimize_runs"] == 0


def test_render_markdown_highlights():
    rows = [
        BenchmarkRow(
            experiment="a",
            model_type="efficientnet",
            variant="b0",
            artifact="model.onnx",
            export_dir="x",
            image_size=224,
            batch_size=1,
            size_mb=10.0,
            latency_ms_cpu=5.0,
            latency_ms_gpu=None,
        ),
        BenchmarkRow(
            experiment="a",
            model_type="efficientnet",
            variant="b0",
            artifact="model_fp16.engine",
            export_dir="x",
            image_size=224,
            batch_size=1,
            size_mb=4.0,
            latency_ms_cpu=None,
            latency_ms_gpu=1.0,
            run_id="run-1",
            model_uri="models:/a/1",
        ),
    ]
    text = render_markdown(rows)
    assert "Fastest GPU: `a` / `model_fp16.engine`" in text
    assert "Smallest artifact: `a` / `model_fp16.engine`" in text
    assert "run-1" in text
    assert "models:/a/1" in text


def test_cli_main_no_runs(tmp_path: Path, capsys, mlflow_env: Path):
    code = main(["--output-dir", str(tmp_path / "out")])
    assert code == 0
    assert "No MLflow optimize metrics found" in capsys.readouterr().out


def test_cli_wires_write(tmp_path: Path):
    with patch(
        "models.benchmarks_report.write_benchmark_report",
        return_value={
            "rows": 0,
            "mlflow_optimize_runs": 0,
            "comparison_md": "benchmarks/comparison.md",
            "comparison_csv": "benchmarks/comparison.csv",
            "summary": "benchmarks/summary.json",
        },
    ) as mocked:
        code = main(["--output-dir", "benchmarks"])
    assert code == 0
    mocked.assert_called_once_with(output_dir="benchmarks")


def test_parse_args_defaults():
    args = parse_args([])
    assert args.output_dir == "benchmarks"
    assert not hasattr(args, "disk_only")
    assert not hasattr(args, "artifacts_root")
