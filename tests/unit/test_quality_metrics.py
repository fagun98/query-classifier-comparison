"""Tests for quality metrics."""

from __future__ import annotations

from benchmark.evaluation.quality_metrics import (
    compute_quality_metrics,
    expected_calibration_error,
    out_of_domain_accuracy,
)


def test_compute_quality_metrics_perfect():
    labels = ["A", "B", "A", "B"]
    preds = ["A", "B", "A", "B"]
    metrics = compute_quality_metrics(labels, preds, labels=["A", "B"])
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0


def test_compute_quality_metrics_with_confidence():
    labels = ["A", "B", "A", "B"]
    preds = ["A", "B", "A", "B"]
    confs = [0.9, 0.8, 0.95, 0.85]
    metrics = compute_quality_metrics(labels, preds, confs, labels=["A", "B"])
    assert "ece" in metrics
    assert metrics["ece"] >= 0.0


def test_expected_calibration_error():
    y_true = ["A", "A", "B", "B"]
    y_pred = ["A", "B", "B", "B"]
    confs = [0.9, 0.6, 0.8, 0.7]
    ece = expected_calibration_error(y_true, y_pred, confs, n_bins=5)
    assert 0.0 <= ece <= 1.0


def test_out_of_domain_accuracy():
    y_true = ["UNKNOWN", "ASSIGNMENT", "UNKNOWN"]
    y_pred = ["UNKNOWN", "ASSIGNMENT", "GRADING"]
    score = out_of_domain_accuracy(y_true, y_pred)
    assert 0.0 <= score <= 1.0
