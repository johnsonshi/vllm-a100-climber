#!/usr/bin/env python3
"""Offline Triton PTX non-regression and SM80/SM86/SM87 PTX+SASS audit utilities.

Usage (library):
  from harness.check_ptx_nonregression import (
      strip_ptx_debug,
      compile_ptx_sha256,
      compile_sass_sha256,
      audit_sm8x_ptx_sass,
      compare_untouched_sass,
  )

Key lessons encoded here:
  1. Use triton.compile(ASTSource(...), target=GPUTarget("cuda", arch, 64), options=...)
     rather than jit_fn.warmup().
  2. Strip DWARF/line metadata (//, .file, .loc, .section .debug_*) and compare full
     64-hex SHA-256 digests across sm_90, sm_100, sm_120.
  3. For SM80 vs SM86 vs SM87 scope decisions, assemble PTX with `ptxas -v` and
     disassemble with `cuobjdump --dump-sass` using Triton's bundled `nvdisasm`.
     Note: offline ASTSource compiles without 16-byte runtime pointer alignment, so
     shared memory / spills can differ from live aligned JIT launches (always compare
     with runtime `ncu --clock-control none` on A100 too).
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

os.environ["TRITON_DISABLE_LINE_INFO"] = "1"


def strip_ptx_debug(ptx: str) -> str:
    """Strip comments, .file/.loc directives, and trailing .section .debug_* blocks."""
    out: list[str] = []
    for line in ptx.splitlines():
        s = line.strip()
        if s.startswith(".section") and ".debug" in s:
            break
        if s.startswith(("//", ".file", ".loc")):
            continue
        out.append(line)
    return "\n".join(out)


def find_triton_nvdisasm() -> str | None:
    """Locate Triton's bundled nvdisasm (required when system nvdisasm is absent)."""
    try:
        import triton

        cand = Path(triton.__file__).resolve().parent / "backends/nvidia/bin/nvdisasm"
        if cand.is_file():
            return str(cand)
    except Exception:
        pass
    return shutil.which("nvdisasm")


def compile_ptx_sha256(
    jit_fn,
    signature: dict[str, str],
    constexprs: dict,
    arch: int,
    options: dict | None = None,
) -> tuple[str, int, str]:
    """Compile a Triton kernel offline for `sm_<arch>` and return `(sha256, smem_bytes, raw_ptx)`."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    compiled = triton.compile(
        ASTSource(fn=jit_fn, signature=signature, constexprs=constexprs),
        target=GPUTarget("cuda", arch, 64),
        options=options or {},
    )
    raw_ptx = compiled.asm["ptx"]
    digest = hashlib.sha256(strip_ptx_debug(raw_ptx).encode("utf-8")).hexdigest()
    return digest, int(compiled.metadata.shared), raw_ptx


@dataclass
class ArchAsmRecord:
    arch: int
    ptx_sha256: str
    sass_sha256: str
    smem_bytes: int
    regs: int
    spill_stores: int
    spill_loads: int
    sass_lines: int


@dataclass
class UntouchedSassDiff:
    case_name: str
    arch: int
    base_sass_sha256: str
    cand_sass_sha256: str
    sass_identical: bool
    base_regs: int
    cand_regs: int
    base_spills: tuple[int, int]
    cand_spills: tuple[int, int]
    base_sass_lines: int
    cand_sass_lines: int


def _ptxas_env() -> dict[str, str]:
    env = os.environ.copy()
    nvdisasm = find_triton_nvdisasm()
    if nvdisasm:
        env["NVDISASM_PATH"] = nvdisasm
        env["PATH"] = f"{Path(nvdisasm).parent}:{env.get('PATH', '')}"
    return env


def _assemble_and_disassemble_ptx(
    raw_ptx: str,
    arch: int,
    td: Path,
    stem: str,
    env: dict[str, str],
) -> tuple[str, int, int, int, int]:
    """Assemble `raw_ptx` for `sm_<arch>` and return `(sass_sha256, regs, sp_st, sp_ld, sass_lines)`."""
    pf = td / f"{stem}_sm{arch}.ptx"
    cf = td / f"{stem}_sm{arch}.cubin"
    pf.write_text(raw_ptx, encoding="utf-8")
    p_out = subprocess.check_output(
        ["ptxas", "-v", f"-arch=sm_{arch}", str(pf), "-o", str(cf)],
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    m_reg = re.search(r"Used (\d+) registers", p_out)
    m_sp = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", p_out)
    regs = int(m_reg.group(1)) if m_reg else -1
    sp_st = int(m_sp.group(1)) if m_sp else 0
    sp_ld = int(m_sp.group(2)) if m_sp else 0

    sass = subprocess.check_output(
        ["cuobjdump", "--dump-sass", str(cf)], text=True, env=env
    )
    sass_lines = [l for l in sass.splitlines() if "/*" in l and "*/" in l]
    sass_sha = hashlib.sha256("\n".join(sass_lines).encode("utf-8")).hexdigest()
    return sass_sha, regs, sp_st, sp_ld, len(sass_lines)


def compile_sass_sha256(
    jit_fn,
    signature: dict[str, str],
    constexprs: dict,
    arch: int = 80,
    options: dict | None = None,
) -> ArchAsmRecord:
    """Compile, assemble, and disassemble one Triton specialization for `sm_<arch>`."""
    env = _ptxas_env()
    ptx_sha, smem, raw_ptx = compile_ptx_sha256(
        jit_fn, signature, constexprs, arch, options=options
    )
    with tempfile.TemporaryDirectory() as td:
        sass_sha, regs, sp_st, sp_ld, n_lines = _assemble_and_disassemble_ptx(
            raw_ptx, arch, Path(td), "k", env
        )
    return ArchAsmRecord(
        arch=arch,
        ptx_sha256=ptx_sha,
        sass_sha256=sass_sha,
        smem_bytes=smem,
        regs=regs,
        spill_stores=sp_st,
        spill_loads=sp_ld,
        sass_lines=n_lines,
    )


def compare_untouched_sass(
    base_jit_fn,
    cand_jit_fn,
    cases: list[tuple[str, dict[str, str], dict, dict | None]],
    arch: int = 80,
) -> tuple[list[UntouchedSassDiff], bool]:
    """Verify untouched regimes on the SAME arch (default sm_80) compile to byte-identical SASS.

    Each entry in `cases` is `(case_name, signature, constexprs, options)` representing a
    regime the PR promises not to change (e.g., `WINDOW=0`, `head_dim=128`, `FP8_SW_DECODE=False`).
    Returns `(diffs, all_sass_identical)`.
    """
    env = _ptxas_env()
    diffs: list[UntouchedSassDiff] = []
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for idx, (case_name, sig, cexpr, opts) in enumerate(cases):
            _, _, base_ptx = compile_ptx_sha256(
                base_jit_fn, sig, cexpr, arch, options=opts
            )
            _, _, cand_ptx = compile_ptx_sha256(
                cand_jit_fn, sig, cexpr, arch, options=opts
            )
            b_sha, b_reg, b_st, b_ld, b_lines = _assemble_and_disassemble_ptx(
                base_ptx, arch, td_path, f"base_{idx}", env
            )
            c_sha, c_reg, c_st, c_ld, c_lines = _assemble_and_disassemble_ptx(
                cand_ptx, arch, td_path, f"cand_{idx}", env
            )
            diffs.append(
                UntouchedSassDiff(
                    case_name=case_name,
                    arch=arch,
                    base_sass_sha256=b_sha,
                    cand_sass_sha256=c_sha,
                    sass_identical=(b_sha == c_sha),
                    base_regs=b_reg,
                    cand_regs=c_reg,
                    base_spills=(b_st, b_ld),
                    cand_spills=(c_st, c_ld),
                    base_sass_lines=b_lines,
                    cand_sass_lines=c_lines,
                )
            )
    return diffs, all(d.sass_identical for d in diffs)


def audit_sm8x_ptx_sass(
    jit_fn,
    signature: dict[str, str],
    constexprs: dict,
    options: dict | None = None,
    archs: tuple[int, ...] = (80, 86, 87),
) -> tuple[list[ArchAsmRecord], bool, bool]:
    """Compile, assemble (`ptxas -v`), and disassemble (`cuobjdump --dump-sass`) across SM8x.

    Returns `(records, all_ptx_identical, all_sass_identical)`.
    If `all_ptx_identical` or `all_sass_identical` is False and SM86/SM87 hardware is
    unavailable for live testing, restrict kernel dispatch strictly to exact SM80.
    """
    env = _ptxas_env()
    records: list[ArchAsmRecord] = []
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for cc in archs:
            ptx_sha, smem, raw_ptx = compile_ptx_sha256(
                jit_fn, signature, constexprs, cc, options=options
            )
            sass_sha, regs, sp_st, sp_ld, n_lines = _assemble_and_disassemble_ptx(
                raw_ptx, cc, td_path, "k", env
            )
            records.append(
                ArchAsmRecord(
                    arch=cc,
                    ptx_sha256=ptx_sha,
                    sass_sha256=sass_sha,
                    smem_bytes=smem,
                    regs=regs,
                    spill_stores=sp_st,
                    spill_loads=sp_ld,
                    sass_lines=n_lines,
                )
            )

    ptx_eq = len({r.ptx_sha256 for r in records}) == 1
    sass_eq = len({r.sass_sha256 for r in records}) == 1
    return records, ptx_eq, sass_eq


if __name__ == "__main__":
    print(
        "Import compile_ptx_sha256 / audit_sm8x_ptx_sass from PR verification scripts.\n"
        "Non-regression targets: sm_90 (90), sm_100 (100), sm_120 (120).\n"
        "Ampere assembly audit targets: sm_80 (80), sm_86 (86), sm_87 (87)."
    )
    sys.exit(0)
