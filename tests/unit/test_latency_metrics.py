"""Tests for latency metrics."""

from __future__ import annotations

import time

from benchmark.evaluation.latency_metrics import measure_latency, percentile, time_call


def test_percentile():
    values = list(range(1, 101))
    assert percentile(values, 50) == 50.5
    assert percentile(values, 95) > 90
    assert percentile([], 50) == 0.0


def test_time_call():
    def slow_add(a, b):
        time.sleep(0.001)
        return a + b

    elapsed, result = time_call(slow_add, 1, 2)
    assert result == 3
    assert elapsed >= 0.0


def test_measure_latency():
    loaded = {"done": False}

    def load():
        loaded["done"] = True

    def predict(text):
        return "ASSIGNMENT", 0.9

    metrics = measure_latency(load, predict, "hello")
    assert loaded["done"]
    assert metrics.load_time_ms >= 0.0
    assert metrics.first_request_ms >= 0.0
