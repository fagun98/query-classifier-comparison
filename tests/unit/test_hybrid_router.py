"""Tests for hybrid router."""

from __future__ import annotations

from unittest.mock import MagicMock

from benchmark.classifiers.hybrid_router_classifier import HybridRouterClassifier, RoutingStats
from benchmark.config import OOD_LABEL


def test_routing_stats():
    stats = RoutingStats()
    stats.record("regex", 1.0)
    stats.record("fast", 2.0)
    data = stats.to_dict()
    assert data["total_queries"] == 2
    assert data["stage_counts"]["regex"] == 1


def test_hybrid_routes_to_regex(tmp_model_dir, monkeypatch):
    hybrid = HybridRouterClassifier(tmp_model_dir / "hybrid")
    hybrid.regex = MagicMock(predict=MagicMock(return_value=("ASSIGNMENT", 0.99)))
    hybrid.fast = MagicMock(predict=MagicMock(return_value=("GRADING", 0.9)))
    hybrid.strong = MagicMock(predict=MagicMock(return_value=("GRADING", 0.9)))
    hybrid.fallback = MagicMock(predict=MagicMock(return_value=(OOD_LABEL, 0.0)))
    hybrid._is_loaded = True

    pred, conf = hybrid.predict("when is homework due")
    assert pred == "ASSIGNMENT"
    assert conf == 0.99


def test_hybrid_falls_back_when_low_confidence(tmp_model_dir):
    hybrid = HybridRouterClassifier(tmp_model_dir / "hybrid")
    hybrid.regex = MagicMock(predict=MagicMock(return_value=("SMALLTALK", 0.2)))
    hybrid.fast = MagicMock(predict=MagicMock(return_value=("GRADING", 0.5)))
    hybrid.strong = MagicMock(predict=MagicMock(return_value=("GRADING", 0.6)))
    hybrid.fallback = MagicMock(predict=MagicMock(return_value=("GRADING", 0.8)))
    hybrid._is_loaded = True

    pred, conf = hybrid.predict("quiz score")
    assert pred == "GRADING"
    assert conf == 0.8
