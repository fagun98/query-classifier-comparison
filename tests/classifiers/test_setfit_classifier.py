"""Tests for SetFit classifier."""

from __future__ import annotations

import pytest

from benchmark.classifiers.setfit_classifier import SetFitClassifier


@pytest.mark.slow
def test_setfit_train_predict(tmp_model_dir, tiny_texts, tiny_labels):
    clf = SetFitClassifier(tmp_model_dir / "setfit")
    clf.train(tiny_texts, tiny_labels)
    pred, conf = clf.predict("Hello there")
    assert pred in tiny_labels
    assert 0.0 <= conf <= 1.0
