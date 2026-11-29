#!/usr/bin/env python3
"""Reusable cold-L2 CUDA-graph CUPTI microbenchmark helper with A100 SOL% reporting."""

from __future__ import annotations

import math
import statistics
from typing import Callable, TypeVar

try:
    import torch
except ImportError:  # Allow CPU-only unit tests to import sizing helpers without PyTorch.
    torch = None  # type: ignore[assignment]

T = TypeVar("T")


def a100_peak_specs() -> tuple[float, float]:
    """Return (peak_hbm_gb_s, peak_bf16_tflops) for the current CUDA device."""
    props = torch.cuda.get_device_properties(0)
    # Query effective memory bandwidth from device props when available; fallback to A100 PCIe 80GB.
    name = props.name.lower()
    if "a100" in name and "sxm" in name:
        return 2039.0, 312.0
    if "a100" in name and "80gb" in name:
        return 1935.0, 312.0
    if "a100" in name:
        return 1555.0, 312.0
    return 1555.0, 312.0


def bench_cupti(
    fn: Callable[[], object],
    *,
    warmup: int = 25,
    reps: int = 100,
    bytes_moved: int = 0,
    flops: int = 0,
    label: str = "kernel",
) -> dict[str, float]:
    """Time `fn` via FlashInfer CUPTI (CUDA graph + cold L2) with fallback to rotating graph replay."""
    try:
        from flashinfer.testing import bench_gpu_time_with_cupti

        times_ms = bench_gpu_time_with_cupti(
            fn,
            dry_run_iters=warmup,
            repeat_iters=reps,
            use_cuda_graph=True,
            l2_flush=True,
        )
        med_us = float(statistics.median(times_ms)) * 1000.0
        p10_us = float(sorted(times_ms)[int(0.1 * len(times_ms))]) * 1000.0
        p90_us = float(sorted(times_ms)[int(0.9 * len(times_ms))]) * 1000.0
    except Exception:
        # Fallback: CUDA graph replay with explicit L2 flush buffer (>40 MB for A100 L2).
        l2_flush = torch.empty(64 * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        samples_us = []
        for _ in range(reps):
            l2_flush.zero_()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            g.replay()
            e.record()
            e.synchronize()
            samples_us.append(s.elapsed_time(e) * 1000.0)
        samples_us.sort()
        med_us = float(statistics.median(samples_us))
        p10_us = float(samples_us[int(0.1 * len(samples_us))])
        p90_us = float(samples_us[int(0.9 * len(samples_us))])

    peak_bw, peak_tf = a100_peak_specs()
    gb_s = (bytes_moved / (med_us * 1e-6) / 1e9) if bytes_moved > 0 else 0.0
    tflops = (flops / (med_us * 1e-6) / 1e12) if flops > 0 else 0.0
    bw_sol = (100.0 * gb_s / peak_bw) if bytes_moved > 0 else 0.0
    tf_sol = (100.0 * tflops / peak_tf) if flops > 0 else 0.0
    print(
        f"[{label}] median={med_us:.2f} us (p10={p10_us:.2f}, p90={p90_us:.2f}) | "
        f"BW={gb_s:.1f} GB/s ({bw_sol:.1f}% SOL) | TFLOPS={tflops:.2f} ({tf_sol:.1f}% SOL)"
    )
    return {
        "median_us": med_us,
        "p10_us": p10_us,
        "p90_us": p90_us,
        "gb_s": gb_s,
        "bw_sol_pct": bw_sol,
        "tflops": tflops,
        "tf_sol_pct": tf_sol,
    }


def bench_rotating_graph(
    fns: list[Callable[[], object]],
    *,
    warmup: int = 5,
    reps: int = 50,
    bytes_per_call: int = 0,
    flops_per_call: int = 0,
    min_l2_flush_bytes: int = 256 * 1024 * 1024,
    label: str = "kernel_rotating",
) -> dict[str, float]:
    """Capture `len(fns)` rotating buffer replicas into ONE CUDA graph for low-jitter cold-L2 timing.

    Recommended for 5-15 us decode kernels where per-replay `cudaEvent` + `l2_flush.zero_()`
    adds launch jitter. Supply enough distinct input replicas so `len(fns) * bytes_per_call >= 256 MiB`
    (> 6x A100's 40 MB L2 cache).
    """
    if not fns:
        raise ValueError("bench_rotating_graph requires at least one callable replica")
    k = len(fns)
    if bytes_per_call > 0 and k * bytes_per_call < min_l2_flush_bytes:
        print(
            f"WARNING [{label}]: rotating footprint {(k * bytes_per_call) / (1024**2):.1f} MiB "
            f"< {min_l2_flush_bytes / (1024**2):.0f} MiB (>6x A100 40 MB L2); L2 may stay warm."
        )

    for _ in range(warmup):
        for fn in fns:
            fn()
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for fn in fns:
            fn()
    torch.cuda.synchronize()

    samples_us: list[float] = []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        e.synchronize()
        samples_us.append((s.elapsed_time(e) * 1000.0) / k)

    samples_us.sort()
    med_us = float(statistics.median(samples_us))
    p10_us = float(samples_us[int(0.1 * len(samples_us))])
    p90_us = float(samples_us[int(0.9 * len(samples_us))])

    peak_bw, peak_tf = a100_peak_specs()
    gb_s = (bytes_per_call / (med_us * 1e-6) / 1e9) if bytes_per_call > 0 else 0.0
    tflops = (flops_per_call / (med_us * 1e-6) / 1e12) if flops_per_call > 0 else 0.0
    bw_sol = (100.0 * gb_s / peak_bw) if bytes_per_call > 0 else 0.0
    tf_sol = (100.0 * tflops / peak_tf) if flops_per_call > 0 else 0.0
    print(
        f"[{label}] (K={k} rotating) median={med_us:.2f} us (p10={p10_us:.2f}, p90={p90_us:.2f}) | "
        f"BW={gb_s:.1f} GB/s ({bw_sol:.1f}% SOL) | TFLOPS={tflops:.2f} ({tf_sol:.1f}% SOL)"
    )
    return {
        "median_us": med_us,
        "p10_us": p10_us,
        "p90_us": p90_us,
        "gb_s": gb_s,
        "bw_sol_pct": bw_sol,
        "tflops": tflops,
        "tf_sol_pct": tf_sol,
        "num_replicas": float(k),
    }


def _tensor_footprint_bytes(obj: object) -> int:
    """Sum unique CUDA storage bytes across nested tensors, tuples, lists, and dicts."""
    if torch is None:
        return 0
    seen_ptrs: set[int] = set()
    total = 0

    def visit(item: object) -> None:
        nonlocal total
        if isinstance(item, torch.Tensor):
            if item.is_cuda:
                storage = item.untyped_storage()
                ptr = int(storage.data_ptr())
                if ptr not in seen_ptrs:
                    seen_ptrs.add(ptr)
                    total += int(storage.nbytes())
        elif isinstance(item, dict):
            for v in item.values():
                visit(v)
        elif isinstance(item, (tuple, list)):
            for v in item:
                visit(v)

    visit(obj)
    return total


def plan_rotating_replicas(
    bytes_per_call: int,
    *,
    min_l2_flush_bytes: int = 256 * 1024 * 1024,
    min_calls_per_graph: int = 8,
    max_replicas: int = 1024,
) -> tuple[int, int]:
    """Return `(num_replicas, calls_per_graph)` so rotating inputs exceed `min_l2_flush_bytes`."""
    if bytes_per_call <= 0:
        raise ValueError("bytes_per_call must be positive when num_replicas is not specified")
    needed = max(2, math.ceil(min_l2_flush_bytes / bytes_per_call))
    num_replicas = min(needed, max_replicas)
    calls_per_graph = max(num_replicas, min_calls_per_graph)
    return num_replicas, calls_per_graph


def _summarize_rotating_samples(
    samples_us: list[float],
    *,
    bytes_per_call: int,
    flops_per_call: int,
    num_replicas: int,
    calls_per_graph: int,
    rotating_mib: float,
    label: str,
) -> dict[str, float]:
    ordered = sorted(samples_us)
    med_us = float(statistics.median(ordered))
    p10_us = float(ordered[int(0.1 * len(ordered))])
    p90_us = float(ordered[int(0.9 * len(ordered))])
    peak_bw, peak_tf = a100_peak_specs()
    gb_s = (bytes_per_call / (med_us * 1e-6) / 1e9) if bytes_per_call > 0 else 0.0
    tflops = (flops_per_call / (med_us * 1e-6) / 1e12) if flops_per_call > 0 else 0.0
    bw_sol = (100.0 * gb_s / peak_bw) if bytes_per_call > 0 else 0.0
    tf_sol = (100.0 * tflops / peak_tf) if flops_per_call > 0 else 0.0
    print(
        f"[{label}] (R={num_replicas}, calls={calls_per_graph}, {rotating_mib:.1f} MiB) "
        f"median={med_us:.2f} us (p10={p10_us:.2f}, p90={p90_us:.2f}) | "
        f"BW={gb_s:.1f} GB/s ({bw_sol:.1f}% SOL) | TFLOPS={tflops:.2f} ({tf_sol:.1f}% SOL)"
    )
    return {
        "median_us": med_us,
        "p10_us": p10_us,
        "p90_us": p90_us,
        "gb_s": gb_s,
        "bw_sol_pct": bw_sol,
        "tflops": tflops,
        "tf_sol_pct": tf_sol,
        "num_replicas": float(num_replicas),
        "calls_per_graph": float(calls_per_graph),
        "rotating_mib": rotating_mib,
    }


def bench_rotating_cuda_graph(
    make_inputs: Callable[[], T],
    base_fn: Callable[[T], object],
    *,
    cand_fn: Callable[[T], object] | None = None,
    warmup: int = 3,
    rounds: int = 10,
    bytes_per_call: int = 0,
    flops_per_call: int = 0,
    min_l2_flush_bytes: int = 256 * 1024 * 1024,
    min_calls_per_graph: int = 8,
    num_replicas: int | None = None,
    label: str = "kernel_rotating",
) -> dict[str, object]:
    """Cold-L2 rotating-buffer single-CUDAGraph benchmark with optional interleaved base/cand ABBA rounds.

    Allocates independent input replicas via `make_inputs()` totaling `>= 256 MiB` (`> 6x` A100's
    40 MB L2 cache) and captures all `calls_per_graph` launches inside one `torch.cuda.CUDAGraph()`.
    When `cand_fn` is provided, captures both graphs over the same rotating replicas and alternates
    execution order (`base->cand` on even rounds, `cand->base` on odd rounds) to cancel clock drift.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required to run bench_rotating_cuda_graph")
    if rounds < 1:
        raise ValueError("rounds must be >= 1")

    first = make_inputs()
    inferred_bytes = bytes_per_call or _tensor_footprint_bytes(first)
    if num_replicas is None:
        r_count, calls_per_graph = plan_rotating_replicas(
            inferred_bytes,
            min_l2_flush_bytes=min_l2_flush_bytes,
            min_calls_per_graph=min_calls_per_graph,
        )
    else:
        if num_replicas < 1:
            raise ValueError("num_replicas must be >= 1")
        r_count = num_replicas
        calls_per_graph = max(r_count, min_calls_per_graph)

    replicas: list[T] = [first] + [make_inputs() for _ in range(r_count - 1)]
    rotating_mib = (r_count * inferred_bytes) / (1024.0 * 1024.0)
    if inferred_bytes > 0 and r_count * inferred_bytes < min_l2_flush_bytes:
        print(
            f"WARNING [{label}]: rotating footprint {rotating_mib:.1f} MiB "
            f"< {min_l2_flush_bytes / (1024**2):.0f} MiB (>6x A100 40 MB L2); L2 may stay warm."
        )

    def capture_one(fn: Callable[[T], object]) -> object:
        for _ in range(warmup):
            for i in range(calls_per_graph):
                fn(replicas[i % r_count])
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for i in range(calls_per_graph):
                fn(replicas[i % r_count])
        torch.cuda.synchronize()
        return g

    def time_graph(g: object) -> float:
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()  # type: ignore[attr-defined]
        e.record()
        e.synchronize()
        return (s.elapsed_time(e) * 1000.0) / calls_per_graph

    g_base = capture_one(base_fn)
    if cand_fn is None:
        base_samples = [time_graph(g_base) for _ in range(rounds)]
        return _summarize_rotating_samples(
            base_samples,
            bytes_per_call=bytes_per_call,
            flops_per_call=flops_per_call,
            num_replicas=r_count,
            calls_per_graph=calls_per_graph,
            rotating_mib=rotating_mib,
            label=label,
        )

    g_cand = capture_one(cand_fn)
    base_samples: list[float] = []
    cand_samples: list[float] = []
    for r_idx in range(rounds):
        if r_idx % 2 == 0:
            base_samples.append(time_graph(g_base))
            cand_samples.append(time_graph(g_cand))
        else:
            cand_samples.append(time_graph(g_cand))
            base_samples.append(time_graph(g_base))

    base_stats = _summarize_rotating_samples(
        base_samples,
        bytes_per_call=bytes_per_call,
        flops_per_call=flops_per_call,
        num_replicas=r_count,
        calls_per_graph=calls_per_graph,
        rotating_mib=rotating_mib,
        label=f"{label}:base",
    )
    cand_stats = _summarize_rotating_samples(
        cand_samples,
        bytes_per_call=bytes_per_call,
        flops_per_call=flops_per_call,
        num_replicas=r_count,
        calls_per_graph=calls_per_graph,
        rotating_mib=rotating_mib,
        label=f"{label}:cand",
    )
    speedup = (
        base_stats["median_us"] / cand_stats["median_us"]
        if cand_stats["median_us"] > 0
        else 0.0
    )
    print(f"[{label}:abba] speedup={speedup:.3f}x ({base_stats['median_us']:.2f} -> {cand_stats['median_us']:.2f} us)")
    return {
        "base": base_stats,
        "cand": cand_stats,
        "speedup": speedup,
        "num_replicas": float(r_count),
        "calls_per_graph": float(calls_per_graph),
        "rotating_mib": rotating_mib,
    }
