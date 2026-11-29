#!/usr/bin/env python3
"""Parse vllm bench forward --profile-dir *.kernels.json outputs and print Amdahl rankings."""

import glob
import json
import os
import sys
from pathlib import Path


def load_case(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def summarize_file(path: str, top_k: int = 15) -> None:
    data = load_case(path)
    case_name = Path(path).name.replace(".rank0.kernels.json", "")
    kernels = data.get("kernels", data if isinstance(data, list) else [])
    span_us = data.get("span_us") if isinstance(data, dict) else None
    busy_us = data.get("busy_us") if isinstance(data, dict) else None
    total_us = sum(float(k.get("time_us", k.get("self_cuda_time_us", 0.0))) for k in kernels)
    print(f"\n### Case: `{case_name}` (sum_kernels={total_us:.1f} us, span={span_us}, busy={busy_us})")
    print("| Rank | Kernel Group | Calls | Total us | Share % | Avg us | Example |")
    print("|---:|---|---:|---:|---:|---:|---|")
    ranked = sorted(
        kernels,
        key=lambda k: float(k.get("time_us", k.get("self_cuda_time_us", 0.0))),
        reverse=True,
    )
    for i, k in enumerate(ranked[:top_k], 1):
        t = float(k.get("time_us", k.get("self_cuda_time_us", 0.0)))
        calls = int(k.get("calls", k.get("count", 0)))
        name = str(k.get("name", k.get("kernel", "?")))[:60]
        ex = str(k.get("example", ""))[:60]
        pct = (100.0 * t / total_us) if total_us > 0 else 0.0
        avg = (t / calls) if calls > 0 else 0.0
        print(f"| {i} | `{name}` | {calls} | {t:.1f} | {pct:.1f}% | {avg:.2f} | `{ex}` |")


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("Usage: rank_kernels.py <profile_dir_or_json_files...>")
    files: list[str] = []
    for arg in sys.argv[1:]:
        if os.path.isdir(arg):
            files.extend(sorted(glob.glob(os.path.join(arg, "*.kernels.json"))))
        else:
            files.append(arg)
    if not files:
        sys.exit("No *.kernels.json files found.")
    for p in files:
        summarize_file(p)


if __name__ == "__main__":
    main()
