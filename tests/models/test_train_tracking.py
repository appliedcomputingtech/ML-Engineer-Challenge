"""Unit tests for train → MLflow metric selection."""

from __future__ import annotations

from models.training.tracking import _final_classify_metrics


def test_final_classify_metrics_uses_best_epoch_not_last():
    summary = {
        "best_metric": 0.9,
        "history": [
            {
                "epoch": 1,
                "train_loss": 1.0,
                "train_accuracy": 0.5,
                "val_loss": 0.8,
                "val_accuracy": 0.7,
                "lr": 0.01,
            },
            {
                "epoch": 2,
                "train_loss": 0.4,
                "train_accuracy": 0.85,
                "val_loss": 0.5,
                "val_accuracy": 0.9,
                "lr": 0.01,
            },
            {
                "epoch": 3,
                "train_loss": 0.3,
                "train_accuracy": 0.95,
                "val_loss": 0.7,
                "val_accuracy": 0.75,
                "lr": 0.001,
            },
        ],
    }
    metrics = _final_classify_metrics(summary)
    assert metrics["epoch"] == 2
    assert metrics["val_accuracy"] == 0.9
    assert metrics["top1"] == 0.9
    assert metrics["accuracy"] == 0.9
    assert metrics["val_loss"] == 0.5
    assert metrics["best_metric"] == 0.9


def test_final_classify_metrics_matches_best_val_loss_monitor():
    summary = {
        "best_metric": 0.4,
        "history": [
            {
                "epoch": 1,
                "val_loss": 0.6,
                "val_accuracy": 0.7,
                "train_loss": 0.8,
                "train_accuracy": 0.6,
                "lr": 0.01,
            },
            {
                "epoch": 2,
                "val_loss": 0.4,
                "val_accuracy": 0.8,
                "train_loss": 0.5,
                "train_accuracy": 0.75,
                "lr": 0.01,
            },
            {
                "epoch": 3,
                "val_loss": 0.55,
                "val_accuracy": 0.82,
                "train_loss": 0.3,
                "train_accuracy": 0.9,
                "lr": 0.01,
            },
        ],
    }
    metrics = _final_classify_metrics(summary)
    assert metrics["epoch"] == 2
    assert metrics["val_loss"] == 0.4
    assert metrics["val_accuracy"] == 0.8
    assert metrics["top1"] == 0.8


def test_final_classify_metrics_empty_history_keeps_best_metric():
    metrics = _final_classify_metrics({"best_metric": 0.91, "history": []})
    assert metrics == {"best_metric": 0.91}
