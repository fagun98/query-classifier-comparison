"""Tests for SVM classifier."""

from __future__ import annotations

from benchmark.classifiers.svm_classifier import SVMClassifier


def test_svm_train_predict(tmp_model_dir, tiny_texts, tiny_labels):
    clf = SVMClassifier(tmp_model_dir / "svm")
    clf.train(tiny_texts, tiny_labels)
    pred, conf = clf.predict("How many gems do I have?")
    assert pred in tiny_labels
    assert 0.0 <= conf <= 1.0


def test_svm_save_load_roundtrip(tmp_model_dir, tiny_texts, tiny_labels):
    clf = SVMClassifier(tmp_model_dir / "svm")
    clf.train(tiny_texts, tiny_labels)
    clf2 = SVMClassifier(tmp_model_dir / "svm")
    clf2.load()
    pred, conf = clf2.predict("Hello there")
    assert pred in tiny_labels
