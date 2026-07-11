"""Tests for regex classifier."""

from __future__ import annotations

from benchmark.classifiers.regex_classifier import RegexClassifier


def test_regex_predict_assignment():
    clf = RegexClassifier()
    clf.train([], [])
    pred, conf = clf.predict("When is my assignment due?")
    assert pred == "ASSIGNMENT"
    assert conf > 0.0


def test_regex_train_load_roundtrip(tmp_model_dir, tiny_texts, tiny_labels):
    clf = RegexClassifier(tmp_model_dir / "regex")
    clf.train(tiny_texts, tiny_labels)
    clf2 = RegexClassifier(tmp_model_dir / "regex")
    clf2.load()
    pred, conf = clf2.predict("What grade did I get on quiz 3?")
    assert pred == "GRADING"
    assert conf > 0.0
