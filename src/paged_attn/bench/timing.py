import statistics
from dataclasses import dataclass
from typing import Callable

import torch


@dataclass
class TimingResult:
    """
    Latency percentiles from one timing run, all in milliseconds.

    `samples_ms` holds every timed iteration, sorted ascending.
    """

    median_ms: float
    p10_ms: float
    p90_ms: float
    samples_ms: list[float]


def cuda_time(fn: Callable[[], object], warmup_iters: int = 10, timed_iters: int = 50) -> TimingResult:
    """Time a GPU callable with CUDA events.

    Flow: run warmup iterations (JIT/autotune/allocator settle), then record a
    start/end event pair around each timed call, sync once at the end, and
    report percentiles instead of the mean so one-off stalls don't skew results.
    """
    for _ in range(warmup_iters):
        fn()
    torch.cuda.synchronize()

    event_pairs = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(timed_iters)
    ]
    for start_event, end_event in event_pairs:
        start_event.record()
        fn()
        end_event.record()
    torch.cuda.synchronize()

    samples_ms = sorted(start.elapsed_time(end) for start, end in event_pairs)
    deciles = statistics.quantiles(samples_ms, n=10)
    return TimingResult(
        median_ms=statistics.median(samples_ms),
        p10_ms=deciles[0],
        p90_ms=deciles[-1],
        samples_ms=samples_ms,
    )


def peak_memory_bytes(fn: Callable[[], object]) -> int:
    """Peak allocated GPU memory during one call, relative to what was allocated before it."""
    torch.cuda.synchronize()
    baseline_bytes = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - baseline_bytes
