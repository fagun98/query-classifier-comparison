"""Latency measurement utilities."""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from typing import Callable

from benchmark.config import LATENCY_WARM_RUNS


@dataclass
class LatencyMetrics:
    load_time_ms: float = 0.0
    first_request_ms: float = 0.0
    warm_p50_ms: float = 0.0
    warm_p95_ms: float = 0.0
    warm_p99_ms: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "load_time_ms": self.load_time_ms,
            "first_request_ms": self.first_request_ms,
            "warm_p50_ms": self.warm_p50_ms,
            "warm_p95_ms": self.warm_p95_ms,
            "warm_p99_ms": self.warm_p99_ms,
        }


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    k = (len(sorted_vals) - 1) * (pct / 100)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def measure_latency(load_fn: Callable[[], None], predict_fn: Callable[[str], tuple], sample_text: str) -> LatencyMetrics:
    start = time.perf_counter()
    load_fn()
    load_time = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    predict_fn(sample_text)
    first_request = (time.perf_counter() - start) * 1000

    warm_times = []
    for _ in range(LATENCY_WARM_RUNS):
        start = time.perf_counter()
        predict_fn(sample_text)
        warm_times.append((time.perf_counter() - start) * 1000)

    return LatencyMetrics(
        load_time_ms=load_time,
        first_request_ms=first_request,
        warm_p50_ms=percentile(warm_times, 50),
        warm_p95_ms=percentile(warm_times, 95),
        warm_p99_ms=percentile(warm_times, 99),
    )


def time_call(fn: Callable, *args, **kwargs) -> tuple[float, object]:
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    elapsed_ms = (time.perf_counter() - start) * 1000
    return elapsed_ms, result
