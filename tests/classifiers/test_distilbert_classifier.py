"""Tests for DistilBERT classifier."""

from __future__ import annotations

import pytest

from benchmark.classifiers.distilbert_classifier import DistilBERTClassifier


@pytest.mark.slow
def test_distilbert_train_predict(tmp_model_dir, tiny_texts, tiny_labels):
    clf = DistilBERTClassifier(tmp_model_dir / "distilbert")
    clf.train(tiny_texts, tiny_labels)
    pred, conf = clf.predict("When is my assignment due?")
    assert pred in tiny_labels
    assert 0.0 <= conf <= 1.0
