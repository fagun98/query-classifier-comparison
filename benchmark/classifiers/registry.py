"""Classifier registry."""

from __future__ import annotations

from typing import Type

from benchmark.classifiers.base import BaseClassifier
from benchmark.config import SLOW_CLASSIFIERS

# Eager imports for fast/lightweight classifiers
from benchmark.classifiers.distilbert_classifier import DistilBERTClassifier
from benchmark.classifiers.fasttext_classifier import FastTextClassifier
from benchmark.classifiers.hybrid_router_classifier import HybridRouterClassifier
from benchmark.classifiers.llm_classifier import LLMClassifier
from benchmark.classifiers.logistic_regression_classifier import LogisticRegressionClassifier
from benchmark.classifiers.modernbert_classifier import ModernBERTClassifier
from benchmark.classifiers.regex_classifier import RegexClassifier
from benchmark.classifiers.semantic_router_classifier import SemanticRouterClassifier
from benchmark.classifiers.sentence_transformer_head_classifier import SentenceTransformerHeadClassifier
from benchmark.classifiers.sentence_transformer_nn_classifier import SentenceTransformerNNClassifier
from benchmark.classifiers.svm_classifier import SVMClassifier


def _get_setfit_classifier():
    from benchmark.classifiers.setfit_classifier import SetFitClassifier
    return SetFitClassifier


CLASSIFIER_REGISTRY: dict[str, Type[BaseClassifier] | callable] = {
    "regex": RegexClassifier,
    "logistic_regression": LogisticRegressionClassifier,
    "svm": SVMClassifier,
    "fasttext": FastTextClassifier,
    "semantic_router": SemanticRouterClassifier,
    "sentence_transformer_nn": SentenceTransformerNNClassifier,
    "sentence_transformer_head": SentenceTransformerHeadClassifier,
    "setfit": _get_setfit_classifier,
    "distilbert": DistilBERTClassifier,
    "modernbert": ModernBERTClassifier,
    "llm": LLMClassifier,
    "hybrid": HybridRouterClassifier,
}


def get_classifier(name: str, model_dir=None) -> BaseClassifier:
    if name not in CLASSIFIER_REGISTRY:
        raise ValueError(f"Unknown classifier: {name}. Available: {list(CLASSIFIER_REGISTRY)}")
    entry = CLASSIFIER_REGISTRY[name]
    if name == "setfit":
        cls = entry()
    else:
        cls = entry
    return cls(model_dir=model_dir)


def list_classifiers(skip_slow: bool = False) -> list[str]:
    if skip_slow:
        return [name for name in CLASSIFIER_REGISTRY if name not in SLOW_CLASSIFIERS]
    return list(CLASSIFIER_REGISTRY.keys())
