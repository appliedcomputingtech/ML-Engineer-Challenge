"""Tests for aggregating export metrics into benchmarks/ reports."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from models.benchmarks_report import main, parse_args
from models.optimization.report import (
    collect_rows,
    discover_export_dirs,
    load_run,
    render_markdown,
    write_benchmark_report,
)


def _write_export_run(
    artifacts_root: Path,
    experiment_dir: str,
    *,
    experiment: str,
    model_type: str,
    variant: str,
    files: dict,
) -> Path:
    export_dir = artifacts_root / experiment_dir / "export"
    export_dir.mkdir(parents=True)
    (export_dir / "export_metrics.json").write_text(
        json.dumps({"files": files}, indent=2) + "\n"
    )
    (export_dir / "manifest.json").write_text(
        json.dumps(
            {
                "experiment": experiment,
                "model_type": model_type,
                "variant": variant,
                "image_size": 224,
                "batch_size": 1,
            },
            indent=2,
        )
        + "\n"
    )
    return export_dir


def test_discover_and_load_rows(tmp_path: Path):
    artifacts = tmp_path / "artifacts"
    _write_export_run(
        artifacts,
        "eff",
        experiment="eff_opt",
        model_type="efficientnet",
        variant="efficientnet_b0",
        files={
            "model.onnx": {"size_mb": 10.0, "latency_ms_cpu": 12.5},
            "model_int8.onnx": {"size_mb": 3.0, "latency_ms_cpu": 8.0},
        },
    )
    _write_export_run(
        artifacts,
        "res",
        experiment="res_opt",
        model_type="resnet",
        variant="resnet50",
        files={
            "model.onnx": {"size_mb": 90.0, "latency_ms_cpu": 20.0},
            "model_fp16.engine": {
                "size_mb": 45.0,
                "latency_ms_gpu": 1.2,
            },
        },
    )

    dirs = discover_export_dirs(artifacts)
    assert len(dirs) == 2
    rows = collect_rows(artifacts)
    assert len(rows) == 4
    assert rows[0].experiment == "eff_opt"
    assert rows[0].artifact == "model.onnx"
    assert rows[0].latency_ms_cpu == 12.5


def test_write_benchmark_report_outputs(tmp_path: Path):
    artifacts = tmp_path / "artifacts"
    out = tmp_path / "benchmarks"
    _write_export_run(
        artifacts,
        "yolo",
        experiment="yolo_opt",
        model_type="yolo",
        variant="yolov8n",
        files={
            "model.onnx": {"size_mb": 6.0, "latency_ms_cpu": 15.0},
            "model_fp16.engine": {"size_mb": 4.0, "latency_ms_gpu": 2.5},
        },
    )

    result = write_benchmark_report(artifacts_root=artifacts, output_dir=out)
    assert result["export_runs"] == 1
    assert result["rows"] == 2
    assert (out / "summary.json").exists()
    assert (out / "comparison.md").exists()
    assert (out / "comparison.csv").exists()

    summary = json.loads((out / "summary.json").read_text())
    assert summary["export_runs"] == 1
    assert len(summary["rows"]) == 2

    markdown = (out / "comparison.md").read_text()
    assert "yolo_opt" in markdown
    assert "model_fp16.engine" in markdown
    assert "Fastest GPU" in markdown
    assert "Fastest CPU" in markdown
    assert "Smallest artifact" in markdown

    csv_text = (out / "comparison.csv").read_text()
    assert "latency_ms_gpu" in csv_text
    assert "yolo_opt" in csv_text


def test_write_benchmark_report_empty_artifacts(tmp_path: Path):
    artifacts = tmp_path / "missing"
    out = tmp_path / "benchmarks"
    result = write_benchmark_report(artifacts_root=artifacts, output_dir=out)
    assert result["export_runs"] == 0
    assert result["rows"] == 0
    markdown = (out / "comparison.md").read_text()
    assert "No `export_metrics.json`" in markdown


def test_load_run_without_manifest(tmp_path: Path):
    export_dir = tmp_path / "my_exp" / "export"
    export_dir.mkdir(parents=True)
    (export_dir / "export_metrics.json").write_text(
        json.dumps({"files": {"model.onnx": {"size_mb": 1.0, "latency_error": "boom"}}})
    )
    rows = load_run(export_dir)
    assert len(rows) == 1
    assert rows[0].experiment == "my_exp"
    assert rows[0].latency_error == "boom"


def test_load_run_malformed_files_is_safe(tmp_path: Path):
    export_dir = tmp_path / "bad" / "export"
    export_dir.mkdir(parents=True)
    (export_dir / "export_metrics.json").write_text(
        json.dumps({"files": ["not", "a", "dict"]})
    )
    assert load_run(export_dir) == []


def test_load_run_ignores_corrupt_manifest(tmp_path: Path):
    export_dir = tmp_path / "corrupt" / "export"
    export_dir.mkdir(parents=True)
    (export_dir / "export_metrics.json").write_text(
        json.dumps({"files": {"model.onnx": {"size_mb": 2.0}}})
    )
    (export_dir / "manifest.json").write_text("{not-json")
    rows = load_run(export_dir)
    assert len(rows) == 1
    assert rows[0].experiment == "corrupt"
    assert rows[0].size_mb == 2.0


def test_load_run_ignores_corrupt_export_metrics(tmp_path: Path):
    export_dir = tmp_path / "broken" / "export"
    export_dir.mkdir(parents=True)
    (export_dir / "export_metrics.json").write_text("{not-json")
    assert load_run(export_dir) == []


def test_collect_rows_skips_corrupt_run(tmp_path: Path):
    artifacts = tmp_path / "artifacts"
    good = artifacts / "good" / "export"
    bad = artifacts / "bad" / "export"
    good.mkdir(parents=True)
    bad.mkdir(parents=True)
    (good / "export_metrics.json").write_text(
        json.dumps({"files": {"model.onnx": {"size_mb": 1.0, "latency_ms_cpu": 2.0}}})
    )
    (good / "manifest.json").write_text(
        json.dumps({"experiment": "good", "model_type": "resnet", "variant": "r50"})
    )
    (bad / "export_metrics.json").write_text("{broken")
    rows = collect_rows(artifacts)
    assert len(rows) == 1
    assert rows[0].experiment == "good"


def test_render_markdown_highlights():
    from models.optimization.report import BenchmarkRow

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
        ),
    ]
    text = render_markdown(rows)
    assert "Fastest GPU: `a` / `model_fp16.engine`" in text
    assert "Smallest artifact: `a` / `model_fp16.engine`" in text


def test_cli_main(tmp_path: Path, capsys):
    artifacts = tmp_path / "artifacts"
    out = tmp_path / "benchmarks"
    _write_export_run(
        artifacts,
        "eff",
        experiment="eff_opt",
        model_type="efficientnet",
        variant="efficientnet_b0",
        files={"model.onnx": {"size_mb": 1.0, "latency_ms_cpu": 2.0}},
    )
    args = [
        "--artifacts-root",
        str(artifacts),
        "--output-dir",
        str(out),
    ]
    assert parse_args(args).output_dir == str(out)
    code = main(args)
    assert code == 0
    printed = capsys.readouterr().out
    assert "Benchmarks report written." in printed
    assert "comparison.md" in printed


def test_cli_main_no_runs(tmp_path: Path, capsys):
    code = main(
        [
            "--artifacts-root",
            str(tmp_path / "empty"),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    assert code == 0
    assert "No export metrics found" in capsys.readouterr().out


def test_cli_wires_write(tmp_path: Path):
    with patch(
        "models.benchmarks_report.write_benchmark_report",
        return_value={
            "export_runs": 0,
            "rows": 0,
            "comparison_md": "benchmarks/comparison.md",
            "comparison_csv": "benchmarks/comparison.csv",
            "summary": "benchmarks/summary.json",
        },
    ) as mocked:
        code = main(
            [
                "--artifacts-root",
                "models/artifacts",
                "--output-dir",
                "benchmarks",
            ]
        )
    assert code == 0
    mocked.assert_called_once_with(
        artifacts_root="models/artifacts",
        output_dir="benchmarks",
    )
