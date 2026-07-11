"""Tests for logistic regression classifier."""

from __future__ import annotations

from benchmark.classifiers.logistic_regression_classifier import LogisticRegressionClassifier


def test_lr_train_predict(tmp_model_dir, tiny_texts, tiny_labels):
    clf = LogisticRegressionClassifier(tmp_model_dir / "lr")
    clf.train(tiny_texts, tiny_labels)
    pred, conf = clf.predict("When is my assignment due?")
    assert pred in tiny_labels
    assert 0.0 <= conf <= 1.0


def test_lr_save_load_roundtrip(tmp_model_dir, tiny_texts, tiny_labels):
    clf = LogisticRegressionClassifier(tmp_model_dir / "lr")
    clf.train(tiny_texts, tiny_labels)
    clf2 = LogisticRegressionClassifier(tmp_model_dir / "lr")
    clf2.load()
    results = clf2.predict_batch(tiny_texts[:3])
    assert len(results) == 3
