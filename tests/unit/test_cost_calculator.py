"""Tests for cost calculator."""

from __future__ import annotations

from benchmark.evaluation.cost_calculator import estimate_cost, hourly_fargate_cost, recommend_resources


def test_hourly_fargate_cost():
    cost = hourly_fargate_cost(vcpu=1.0, gb_ram=2.0)
    assert cost > 0.0


def test_estimate_cost():
    estimate = estimate_cost(monthly_queries=1_000_000)
    assert estimate.monthly_infrastructure_cost > 0.0
    assert estimate.cost_per_1m_requests > 0.0
    assert estimate.cost_per_1k_requests < estimate.cost_per_1m_requests


def test_recommend_resources():
    vcpu, gb_ram = recommend_resources(peak_rss_mb=1200, throughput_rps=60)
    assert vcpu >= 0.5
    assert gb_ram >= 1.0
