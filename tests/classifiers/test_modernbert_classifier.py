"""Tests for ModernBERT classifier."""

from __future__ import annotations

import pytest

from benchmark.classifiers.modernbert_classifier import ModernBERTClassifier


@pytest.mark.slow
def test_modernbert_train_predict(tmp_model_dir, tiny_texts, tiny_labels):
    clf = ModernBERTClassifier(tmp_model_dir / "modernbert")
    clf.train(tiny_texts, tiny_labels)
    pred, conf = clf.predict("Explain chapter 4")
    assert pred in tiny_labels
    assert 0.0 <= conf <= 1.0
