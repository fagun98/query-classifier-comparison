"""Tests for memory metrics."""

from __future__ import annotations

from benchmark.evaluation.memory_metrics import directory_size_mb, measure_memory


def test_directory_size_mb(tmp_path):
    (tmp_path / "a.txt").write_text("hello")
    size = directory_size_mb(tmp_path)
    assert size > 0.0


def test_measure_memory(tmp_path):
    def predict(text):
        return "ASSIGNMENT", 0.9

    metrics = measure_memory(tmp_path, predict, ["hello", "grade"])
    assert metrics.rss_after_load_mb > 0.0
    assert metrics.peak_rss_mb >= metrics.rss_after_load_mb
