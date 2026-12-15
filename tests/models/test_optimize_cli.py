"""CLI smoke tests for ``python -m models.optimize``."""

from __future__ import annotations

from unittest.mock import patch

from models.optimize import main, parse_args


def test_parse_args_requires_config():
    args = parse_args(["--config", "configs/optimize/eff.yml", "--allow-dirty"])
    assert args.config == "configs/optimize/eff.yml"


def test_main_prints_summary_and_skipped(capsys):
    summary = {
        "export_dir": "models/artifacts/x/export",
        "artifacts": {"onnx_fp32": "models/artifacts/x/export/model.onnx"},
        "skipped": {"engine_fp16": "CUDA is not available"},
        "metrics": {
            "files": {
                "model.onnx": {"size_mb": 1.5, "latency_ms_cpu": 2.25},
            }
        },
        "export_metrics": "models/artifacts/x/export/export_metrics.json",
    }
    with patch("models.optimize.optimize_from_path", return_value=summary) as mocked:
        code = main(["--config", "configs/optimize/eff.yml", "--allow-dirty"])

    assert code == 0
    mocked.assert_called_once()
    assert mocked.call_args.args[0] == "configs/optimize/eff.yml"
    assert mocked.call_args.kwargs["model_uri"] is None
    assert mocked.call_args.kwargs["git"] is not None
    out = capsys.readouterr().out
    assert "Optimization complete." in out
    assert "engine_fp16" in out
    assert "CUDA is not available" in out
    assert "Benchmark results:" in out
    assert "model.onnx" in out
    assert "cpu=2.250 ms" in out
    assert "Saved metrics to models/artifacts/x/export/export_metrics.json" in out


def test_parse_args_model_uri():
    args = parse_args(
        [
            "--config",
            "configs/optimize/eff.yml",
            "--model-uri",
            "models:/demo/1",
            "--allow-dirty",
        ]
    )
    assert args.model_uri == "models:/demo/1"


def test_main_passes_model_uri(capsys):
    with patch(
        "models.optimize.optimize_from_path",
        return_value={"artifacts": {}, "skipped": {}, "metrics": {"files": {}}},
    ) as mocked:
        assert (
            main(
                [
                    "--config",
                    "configs/optimize/eff.yml",
                    "--model-uri",
                    "models:/demo/1",
                    "--allow-dirty",
                ]
            )
            == 0
        )
    mocked.assert_called_once()
    assert mocked.call_args.args[0] == "configs/optimize/eff.yml"
    assert mocked.call_args.kwargs["model_uri"] == "models:/demo/1"


def test_optimization_package_lazy_pipeline_exports():
    import models.optimization as opt

    assert callable(opt.run_optimize)
    assert callable(opt.optimize_from_path)


def test_optimize_from_path_wires_loader(tmp_path):
    from models.optimization.pipeline import optimize_from_path

    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = tmp_path / "opt.yml"
    cfg.write_text(
        "\n".join(
            [
                "experiment:",
                "  name: opt",
                f"  output_dir: {tmp_path / 'out'}",
                "model:",
                "  architecture: efficientnet",
                "  variant: efficientnet_b0",
                "  num_classes: 3",
                f"  weights_path: {weights}",
                "  mlflow_model_uri: models:/test_model/1",
                "export:",
                "  formats: [onnx]",
                "calibration: {}",
            ]
        )
    )

    with patch(
        "models.optimization.pipeline.run_optimize",
        return_value={"export_dir": str(tmp_path / "out" / "export")},
    ) as mocked:
        result = optimize_from_path(cfg)

    assert result["export_dir"].endswith("export")
    mocked.assert_called_once()
    config_arg = mocked.call_args.args[0]
    assert config_arg.model.variant == "efficientnet_b0"


def test_optimize_from_path_model_uri_ignores_missing_weights(tmp_path):
    from models.optimization.pipeline import optimize_from_path

    cfg = tmp_path / "opt.yml"
    missing = tmp_path / "gone.pt"
    cfg.write_text(
        "\n".join(
            [
                "experiment:",
                "  name: opt",
                f"  output_dir: {tmp_path / 'out'}",
                "model:",
                "  architecture: efficientnet",
                "  variant: efficientnet_b0",
                "  num_classes: 3",
                f"  weights_path: {missing}",
                "  mlflow_model_uri: models:/test_model/1",
                "export:",
                "  formats: [onnx]",
                "calibration: {}",
            ]
        )
    )

    with patch(
        "models.optimization.pipeline.run_optimize",
        return_value={"export_dir": str(tmp_path / "out" / "export")},
    ) as mocked:
        optimize_from_path(cfg, model_uri="models:/demo/1")

    config_arg = mocked.call_args.args[0]
    assert config_arg.model.weights_path is None
    assert config_arg.model.mlflow_model_uri == "models:/demo/1"
