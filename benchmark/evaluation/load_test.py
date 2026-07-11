"""Load and throughput testing."""

from __future__ import annotations

import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

from benchmark.config import BATCH_SIZES, LOAD_CONCURRENCY_LEVELS
from benchmark.evaluation.latency_metrics import percentile


@dataclass
class LoadTestResults:
    single_query_p50_ms: float = 0.0
    concurrent: dict[int, dict[str, float]] | None = None
    batch: dict[int, dict[str, float]] | None = None
    throughput_rps: float = 0.0

    def to_dict(self) -> dict:
        return {
            "single_query_p50_ms": self.single_query_p50_ms,
            "concurrent": self.concurrent or {},
            "batch": self.batch or {},
            "throughput_rps": self.throughput_rps,
        }


def run_single_query_test(predict_fn: Callable[[str], tuple], texts: list[str]) -> float:
    times = []
    for text in texts:
        start = time.perf_counter()
        predict_fn(text)
        times.append((time.perf_counter() - start) * 1000)
    return percentile(times, 50)


def run_concurrent_test(
    predict_fn: Callable[[str], tuple],
    texts: list[str],
    workers: int,
) -> dict[str, float]:
    def task(text: str) -> float:
        start = time.perf_counter()
        predict_fn(text)
        return (time.perf_counter() - start) * 1000

    with ThreadPoolExecutor(max_workers=workers) as executor:
        start = time.perf_counter()
        times = list(executor.map(task, texts))
        elapsed = time.perf_counter() - start

    return {
        "p50_ms": percentile(times, 50),
        "p95_ms": percentile(times, 95),
        "p99_ms": percentile(times, 99),
        "throughput_rps": len(texts) / elapsed if elapsed > 0 else 0.0,
    }


def run_batch_test(
    predict_batch_fn: Callable[[list[str]], list],
    texts: list[str],
    batch_size: int,
) -> dict[str, float]:
    times = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        start = time.perf_counter()
        predict_batch_fn(batch)
        times.append((time.perf_counter() - start) * 1000)
    total_time_s = sum(times) / 1000
    return {
        "avg_batch_ms": statistics.mean(times) if times else 0.0,
        "throughput_rps": len(texts) / total_time_s if total_time_s > 0 else 0.0,
    }


def run_load_tests(
    predict_fn: Callable[[str], tuple],
    predict_batch_fn: Callable[[list[str]], list],
    texts: list[str],
) -> LoadTestResults:
    concurrent_results = {}
    for workers in LOAD_CONCURRENCY_LEVELS:
        sample = (texts * ((workers // len(texts)) + 1))[: max(workers, len(texts))]
        concurrent_results[workers] = run_concurrent_test(predict_fn, sample, workers)

    batch_results = {}
    for batch_size in BATCH_SIZES:
        batch_results[batch_size] = run_batch_test(predict_batch_fn, texts, batch_size)

    single_p50 = run_single_query_test(predict_fn, texts)
    best_throughput = max(
        [concurrent_results[w]["throughput_rps"] for w in concurrent_results]
        + [batch_results[b]["throughput_rps"] for b in batch_results],
        default=0.0,
    )

    return LoadTestResults(
        single_query_p50_ms=single_p50,
        concurrent=concurrent_results,
        batch=batch_results,
        throughput_rps=best_throughput,
    )
