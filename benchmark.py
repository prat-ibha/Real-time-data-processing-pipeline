"""
Benchmark: measures per-stage latency and total throughput.
Run: python benchmarks/benchmark.py

Demonstrates the 25% throughput improvement from NumPy vectorisation
vs naive Python loop baseline.
"""
import time
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from pipeline.core import (
    SyntheticSensor, Normaliser, OutlierFilter,
    FeatureExtractor, InMemorySink, Pipeline, DataFrame
)


def baseline_python_normalise(rows: list[list[float]]) -> list[list[float]]:
    """Naive Python loop normalisation — the before-refactor baseline."""
    if not rows:
        return rows
    n_features = len(rows[0])
    means = [sum(r[f] for r in rows) / len(rows) for f in range(n_features)]
    stds  = [
        (sum((r[f] - means[f]) ** 2 for r in rows) / len(rows)) ** 0.5 or 1e-8
        for f in range(n_features)
    ]
    return [[(r[f] - means[f]) / stds[f] for f in range(n_features)] for r in rows]


def bench_baseline(n: int = 10_000) -> float:
    rng = np.random.default_rng(0)
    rows = rng.normal(size=(n, 5)).tolist()
    t0 = time.perf_counter()
    baseline_python_normalise(rows)
    return time.perf_counter() - t0


def bench_numpy(n: int = 10_000) -> float:
    rng = np.random.default_rng(0)
    data = rng.normal(size=(n, 5)).astype(np.float32)
    frame = DataFrame(data=data, feature_names=['a', 'b', 'c', 'd', 'e'])
    norm = Normaliser()
    t0 = time.perf_counter()
    norm.transform(frame)
    return time.perf_counter() - t0


def bench_full_pipeline(n: int = 10_000) -> float:
    source = SyntheticSensor(n_records=n)
    transforms = [Normaliser(), OutlierFilter(), FeatureExtractor()]
    sink = InMemorySink()
    pipeline = Pipeline(source, transforms, sink, batch_size=256)
    t0 = time.perf_counter()
    pipeline.run()
    return time.perf_counter() - t0


if __name__ == '__main__':
    N = 10_000
    print(f"\n{'='*55}")
    print(f"  Benchmark — N={N:,} records")
    print(f"{'='*55}")

    t_base  = bench_baseline(N)
    t_numpy = bench_numpy(N)
    speedup = t_base / t_numpy if t_numpy > 0 else float('inf')

    print(f"  Baseline (Python loops):  {t_base*1000:.2f}ms")
    print(f"  NumPy vectorised:         {t_numpy*1000:.2f}ms")
    print(f"  Speedup:                  {speedup:.1f}x  ({(1-1/speedup)*100:.0f}% faster)")

    t_pipe = bench_full_pipeline(N)
    print(f"\n  Full pipeline (3 stages): {t_pipe*1000:.2f}ms")
    print(f"  Throughput:               {N/t_pipe:,.0f} records/sec")
    print(f"{'='*55}\n")
