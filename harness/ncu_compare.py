#!/usr/bin/env python3
"""Nsight Compute (`ncu --clock-control none`) A/B kernel counter runner & CSV parser.

Encodes critical A100 profiling rules:
  1. Always pass `--clock-control none` (default `--clock-control base` locks A100 SM
     clocks down to 1095 MHz while keeping HBM2e at 1512 MHz, skewing compute-vs-HBM
     comparisons such as BF16 vs software FP8 unpack by ~29%).
  2. Always parse `ncu --csv` via Python `csv.DictReader` (never `awk -F,`, which
     breaks on quoted comma-formatted numbers like `"2,834,432"`).
  3. Run probe scripts from `cwd="/tmp"` so Python's `sys.path[0]` never overrides
     `PYTHONPATH`.
  4. Report `l1tex__t_sectors_pipe_lsu_mem_local_op_{ld,st}.sum` accurately as
     local-memory sectors (`LocSec`), not assumed register spills.

Example:
  python3 harness/ncu_compare.py \
    --base-wt /mnt/nvme/vllm --cand-wt /mnt/nvme/vllm-wt/my-pr \
    --probe /tmp/ncu_probe.py --cases decode_c16_full verify_c16_full \
    --base-kernel "_rel_attention_kernel" --cand-kernel "_rel_attention_sm80_kernel" \
    --out-dir /mnt/nvme/results/ncu_compare
"""

from __future__ import annotations

import argparse
import csv
import glob
import io
import os
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_METRICS = [
    "gpu__time_duration.sum",
    "launch__registers_per_thread",
    "launch__shared_mem_per_block_allocated",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
]


def find_ncu() -> str:
    hit = shutil.which("ncu")
    if hit:
        return hit
    cands = sorted(glob.glob("/opt/nvidia/nsight-compute/*/target/*/ncu"))
    if cands:
        return cands[-1]
    raise FileNotFoundError("Could not locate `ncu` on PATH or under /opt/nvidia/nsight-compute")


def run_ncu_single(
    ncu_bin: str,
    worktree: str,
    probe: str,
    probe_args: list[str],
    kernel_regex: str,
    raw_csv_path: Path,
    launch_skip: int = 1,
    metrics: list[str] = DEFAULT_METRICS,
) -> dict[str, float]:
    env = os.environ.copy()
    env["PYTHONPATH"] = worktree
    cmd = [
        ncu_bin,
        "--clock-control",
        "none",
        "--csv",
        "--metrics",
        ",".join(metrics),
        "--kernel-name",
        f"regex:{kernel_regex}",
        "--launch-skip",
        str(launch_skip),
        "--launch-count",
        "1",
        sys.executable,
        probe,
        *probe_args,
    ]
    out = subprocess.check_output(
        cmd, env=env, cwd="/tmp", stderr=subprocess.STDOUT, text=True
    )
    raw_csv_path.write_text(out, encoding="utf-8")
    csv_lines = [l for l in out.splitlines() if l.startswith('"ID"') or l.startswith('"0"')]
    if len(csv_lines) < 2:
        raise RuntimeError(f"NCU produced no metric rows; see {raw_csv_path}")
    parsed: dict[str, float] = {}
    for row in csv.DictReader(io.StringIO("\n".join(csv_lines))):
        name = row["Metric Name"]
        val = float(row["Metric Value"].replace(",", ""))
        unit = row.get("Metric Unit", "")
        if name == "gpu__time_duration.sum":
            if unit == "ms":
                val *= 1000.0
            elif unit == "ns":
                val /= 1000.0
        elif name == "launch__shared_mem_per_block_allocated":
            if unit == "Kbyte":
                val *= 1024.0
        parsed[name] = val
    return parsed


def git_info(wt: str) -> tuple[str, str]:
    sha = subprocess.check_output(["git", "-C", wt, "rev-parse", "--short", "HEAD"], text=True).strip()
    tree = subprocess.check_output(["git", "-C", wt, "rev-parse", "HEAD^{tree}"], text=True).strip()
    return sha, tree


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-wt", required=True)
    ap.add_argument("--cand-wt", required=True)
    ap.add_argument("--probe", required=True)
    ap.add_argument("--cases", nargs="+", required=True, help="Case args (space-delimited; use ':' for multi-arg)")
    ap.add_argument("--base-kernel", required=True)
    ap.add_argument("--cand-kernel", default=None)
    ap.add_argument("--launch-skip", type=int, default=1)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    ncu_bin = find_ncu()
    out_dir = Path(args.out_dir)
    raw_dir = out_dir / "ncu_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cand_kernel = args.cand_kernel or args.base_kernel

    b_sha, b_tree = git_info(args.base_wt)
    c_sha, c_tree = git_info(args.cand_wt)
    (out_dir / "provenance.txt").write_text(
        f"NCU_BIN={ncu_bin}\nBASE_WT={args.base_wt} SHA={b_sha} TREE={b_tree}\n"
        f"CAND_WT={args.cand_wt} SHA={c_sha} TREE={c_tree}\n",
        encoding="utf-8",
    )

    hdr = (
        f"{'Case':20s} | {'Base us':>8s} | {'Cand us':>8s} | {'Spd':>5s} | "
        f"{'Regs':>9s} | {'Smem B':>13s} | {'Warps%':>13s} | {'DRAM%':>13s} | {'LocSec ld/st B->C':>20s}"
    )
    lines = [hdr, "-" * len(hdr)]
    print(hdr)
    print("-" * len(hdr))

    for spec in args.cases:
        probe_args = spec.split(":")
        slug = spec.replace(":", "_")
        b = run_ncu_single(
            ncu_bin, args.base_wt, args.probe, probe_args, args.base_kernel,
            raw_dir / f"base_{slug}.csv", launch_skip=args.launch_skip,
        )
        c = run_ncu_single(
            ncu_bin, args.cand_wt, args.probe, probe_args, cand_kernel,
            raw_dir / f"cand_{slug}.csv", launch_skip=args.launch_skip,
        )
        bt, ct = b["gpu__time_duration.sum"], c["gpu__time_duration.sum"]
        rb, rc = int(b["launch__registers_per_thread"]), int(c["launch__registers_per_thread"])
        sb, sc = int(b["launch__shared_mem_per_block_allocated"]), int(c["launch__shared_mem_per_block_allocated"])
        wb, wc = b["sm__warps_active.avg.pct_of_peak_sustained_active"], c["sm__warps_active.avg.pct_of_peak_sustained_active"]
        db, dc = b["dram__throughput.avg.pct_of_peak_sustained_elapsed"], c["dram__throughput.avg.pct_of_peak_sustained_elapsed"]
        bld, bst = int(b["l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum"]), int(b["l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"])
        cld, cst = int(c["l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum"]), int(c["l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"])
        row = (
            f"{slug:20s} | {bt:8.1f} | {ct:8.1f} | {bt/ct:4.2f}x | "
            f"{rb:3d}->{rc:<4d} | {sb:6d}->{sc:<6d} | {wb:5.2f}->{wc:5.2f}% | "
            f"{db:5.2f}->{dc:5.2f}% | {bld}/{bst}->{cld}/{cst}"
        )
        print(row)
        lines.append(row)

    (out_dir / "ncu_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
