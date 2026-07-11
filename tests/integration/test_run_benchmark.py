"""Integration tests for benchmark runner."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from benchmark.data.generate_dataset import generate_all_datasets
from benchmark.run_benchmark import benchmark_classifier, ensure_data


def test_ensure_data_generates_files(tmp_path, monkeypatch):
    from benchmark import config

    data_dir = tmp_path / "data"
    monkeypatch.setattr(config, "DATA_DIR", data_dir)
    ensure_data(data_dir=data_dir)
    assert (data_dir / "train.csv").exists()


def test_benchmark_classifier_regex_and_lr(tmp_path, monkeypatch):
    from benchmark import config

    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    models_dir = tmp_path / "models"
    generate_all_datasets(data_dir)

    monkeypatch.setattr(config, "DATA_DIR", data_dir)
    monkeypatch.setattr(config, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(config, "MODELS_DIR", models_dir)
    monkeypatch.setattr(config, "PREDICTIONS_DIR", results_dir / "predictions")
    monkeypatch.setattr(config, "CONFUSION_DIR", results_dir / "confusion")

    predictions_dir = results_dir / "predictions"
    confusion_dir = results_dir / "confusion"

    for name in ["regex", "logistic_regression"]:
        result = benchmark_classifier(
            name,
            skip_train=False,
            output_dir=results_dir,
            data_dir=data_dir,
            models_dir=models_dir,
            predictions_dir=predictions_dir,
            confusion_dir=confusion_dir,
        )
        assert result["classifier"] == name
        assert "test_macro_f1" in result
        assert result["warm_p50_ms"] >= 0.0

    csv_path = results_dir / "benchmark_results.csv"
    assert csv_path.exists()
    df = pd.read_csv(csv_path)
    assert len(df) == 2
