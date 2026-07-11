"""Tests for load testing."""

from __future__ import annotations

import time

from benchmark.evaluation.load_test import run_batch_test, run_concurrent_test, run_load_tests, run_single_query_test


class MockClassifier:
    def predict(self, text):
        time.sleep(0.001)
        return "ASSIGNMENT", 0.9

    def predict_batch(self, texts):
        return [("ASSIGNMENT", 0.9) for _ in texts]


def test_run_single_query_test():
    clf = MockClassifier()
    texts = ["hello", "grade", "due"]
    p50 = run_single_query_test(clf.predict, texts)
    assert p50 >= 0.0


def test_run_concurrent_test():
    clf = MockClassifier()
    texts = ["hello"] * 10
    result = run_concurrent_test(clf.predict, texts, workers=5)
    assert "p50_ms" in result
    assert result["throughput_rps"] > 0.0


def test_run_batch_test():
    clf = MockClassifier()
    texts = ["hello"] * 8
    result = run_batch_test(clf.predict_batch, texts, batch_size=4)
    assert result["throughput_rps"] > 0.0


def test_run_load_tests():
    clf = MockClassifier()
    texts = ["hello", "grade", "due", "gems"]
    results = run_load_tests(clf.predict, clf.predict_batch, texts)
    assert results.throughput_rps >= 0.0
    assert results.concurrent is not None
