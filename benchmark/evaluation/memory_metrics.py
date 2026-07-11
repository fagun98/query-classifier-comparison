"""Memory and resource usage metrics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import psutil


@dataclass
class MemoryMetrics:
    model_size_mb: float = 0.0
    rss_after_load_mb: float = 0.0
    peak_rss_mb: float = 0.0
    cpu_percent: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "model_size_mb": self.model_size_mb,
            "rss_after_load_mb": self.rss_after_load_mb,
            "peak_rss_mb": self.peak_rss_mb,
            "cpu_percent": self.cpu_percent,
        }


def directory_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return total / (1024 * 1024)


def current_rss_mb() -> float:
    process = psutil.Process()
    return process.memory_info().rss / (1024 * 1024)


def measure_memory(model_dir: Path, predict_fn, sample_texts: list[str]) -> MemoryMetrics:
    process = psutil.Process()
    cpu_before = process.cpu_percent(interval=None)
    rss_after_load = current_rss_mb()
    peak = rss_after_load

    for text in sample_texts:
        predict_fn(text)
        rss = current_rss_mb()
        peak = max(peak, rss)

    cpu_after = process.cpu_percent(interval=0.1)
    return MemoryMetrics(
        model_size_mb=directory_size_mb(model_dir),
        rss_after_load_mb=rss_after_load,
        peak_rss_mb=peak,
        cpu_percent=max(cpu_before, cpu_after),
    )
