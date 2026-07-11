"""Fargate cost estimation."""

from __future__ import annotations

from dataclasses import dataclass

from benchmark.config import (
    FARGATE_GB_PRICE_PER_HOUR,
    FARGATE_GB_RAM,
    FARGATE_MONTHLY_HOURS,
    FARGATE_VCPU,
    FARGATE_VCPU_PRICE_PER_HOUR,
    MONTHLY_QUERY_COUNT,
)


@dataclass
class CostEstimate:
    monthly_infrastructure_cost: float
    cost_per_1k_requests: float
    cost_per_1m_requests: float
    production_monthly_cost: float
    ram_tier_delta: float = 0.0
    cpu_tier_delta: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "monthly_infrastructure_cost": self.monthly_infrastructure_cost,
            "cost_per_1k_requests": self.cost_per_1k_requests,
            "cost_per_1m_requests": self.cost_per_1m_requests,
            "production_monthly_cost": self.production_monthly_cost,
            "ram_tier_delta": self.ram_tier_delta,
            "cpu_tier_delta": self.cpu_tier_delta,
        }


def hourly_fargate_cost(vcpu: float = FARGATE_VCPU, gb_ram: float = FARGATE_GB_RAM) -> float:
    return (vcpu * FARGATE_VCPU_PRICE_PER_HOUR) + (gb_ram * FARGATE_GB_PRICE_PER_HOUR)


def monthly_fargate_cost(
    vcpu: float = FARGATE_VCPU,
    gb_ram: float = FARGATE_GB_RAM,
    hours: float = FARGATE_MONTHLY_HOURS,
) -> float:
    return hourly_fargate_cost(vcpu, gb_ram) * hours


def estimate_cost(
    monthly_queries: int = MONTHLY_QUERY_COUNT,
    vcpu: float = FARGATE_VCPU,
    gb_ram: float = FARGATE_GB_RAM,
    required_gb_ram: float | None = None,
    required_vcpu: float | None = None,
) -> CostEstimate:
    base_monthly = monthly_fargate_cost(vcpu, gb_ram)
    cost_per_query = base_monthly / monthly_queries if monthly_queries else 0.0

    ram_delta = 0.0
    if required_gb_ram and required_gb_ram > gb_ram:
        upgraded = monthly_fargate_cost(vcpu, required_gb_ram)
        ram_delta = upgraded - base_monthly

    cpu_delta = 0.0
    if required_vcpu and required_vcpu > vcpu:
        upgraded = monthly_fargate_cost(required_vcpu, gb_ram)
        cpu_delta = upgraded - base_monthly

    return CostEstimate(
        monthly_infrastructure_cost=base_monthly,
        cost_per_1k_requests=cost_per_query * 1000,
        cost_per_1m_requests=cost_per_query * 1_000_000,
        production_monthly_cost=base_monthly,
        ram_tier_delta=ram_delta,
        cpu_tier_delta=cpu_delta,
    )


def recommend_resources(peak_rss_mb: float, throughput_rps: float) -> tuple[float, float]:
    gb_ram = max(0.5, round((peak_rss_mb / 1024) * 1.5, 1))
    vcpu = 0.25 if throughput_rps < 10 else (0.5 if throughput_rps < 50 else 1.0)
    return vcpu, gb_ram
