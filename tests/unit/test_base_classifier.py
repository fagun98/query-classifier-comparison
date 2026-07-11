"""Tests for base classifier."""

from __future__ import annotations

from benchmark.classifiers.base import BaseClassifier


class DummyClassifier(BaseClassifier):
    name = "dummy"

    def train(self, texts, labels):
        self._is_loaded = True

    def load(self):
        self._is_loaded = True

    def predict(self, text):
        return "ASSIGNMENT", 0.9


def test_predict_batch_default(tmp_model_dir):
    clf = DummyClassifier(tmp_model_dir)
    clf.train([], [])
    results = clf.predict_batch(["a", "b"])
    assert len(results) == 2
    assert results[0][0] == "ASSIGNMENT"


def test_save_and_load_metadata(tmp_model_dir):
    clf = DummyClassifier(tmp_model_dir)
    clf.save_metadata({"foo": "bar"})
    assert clf.load_metadata()["foo"] == "bar"
