<!-- markdownlint-disable -->

## Overview

Add an exact-SM80 fast path inside `vllm/models/inkling2/nvidia/ops/attention_sm90.py` (gated by `IS_SM80: tl.constexpr = False`) and an SM80 fused/split-KV prefill path for Inkling 2 (BF16/FP16 KV), preserving identical compiled PTX on Hopper, Blackwell, and SM12x.

On A100 (SM80), Inkling 2's fallback to `_rel_attention_kernel` issues uncoalesced `K` loads (`N` innermost), gathers `block_table` per key token even when `PAGE >= BLOCK_N`, evaluates masked `rel_logits` on >98% interior blocks at 64K, hits `4.18M` local-memory sectors on DSpark verify (`BM=32, BN=128`), and launches only 32 CTAs across 108 SMs on a `128@64K` cached-prefix prefill with a separate `_gate_sink_kernel`.

- **Part 2 of 2** alongside #70581 (SM80 FP8 KV cache); advances #69156.
- Complementary to #69711 (Hopper prefill), #70034 (split-KV decode), #70269, #70530, and #69486; disables split-KV prefill under `VLLM_BATCH_INVARIANT` (#70529).

## Claims

- **Long-context cached-prefix forward speedup (A100 80 GB, real `Inkling-2-Mini` weights, `VLLM_GPU_SYNC_CHECK=error`):**
  - `128@64K` cached-prefix forward: `73.45 -> 38.33 ms` (**-47.81%, 1.92x**); `512@64K`: `101.70 -> 83.69 ms` (**-17.71%, 1.22x**); all 7 tested decode, verify, and prefix shapes improved (`-0.57%` to `-47.81%`).
- **Kernel efficiency (`ncu --clock-control none` & `nsys`):**
  - DSpark verify (`16x8@8K`): `408.5 -> 347.8 us` (**1.17x**), local-memory sectors `4.18M -> 0` (`255` regs, `50,304` B smem).
  - Full-attention decode (`16x1@8K`): `327.9 -> 317.5 us` (`168` regs, `42,112` B smem, `0/0` local-memory sectors).
  - `nsys` `128@64K`: relative-attention GPU time **-45.4%** (`261.90 -> 143.09 ms`); `_gate_sink_kernel` `240 -> 0` calls.
- **Serving & bit-exactness (A100 80 GB, `--gpu-memory-utilization` unset):**
  - Hot shared-prefix `30.6K` (`c=1`): median TTFT **-15.58%** (no-draft) / **-16.23%** (+9.21% tok/s, DSpark); fresh `7.6K` prefill TTFT `-1.76%` / `-1.78%`.
  - Teacher-forced prompt logprobs match baseline with **0.0** max/mean abs diff across 242 tokens (`PPL 11.023485`), `4/4` exact greedy outputs.
- **Non-SM80 isolation & caveats:** `IS_SM80=False` keeps the original loop verbatim; **18/18** sampled offline PTX SHA-256 digests match `main` across `sm_90`/`sm_100`/`sm_120`. Concurrent DSpark `c=16` (`3.8K` prompts) had higher median ITL (`+40.06%`) with faster median E2EL (`-2.14%`) and `+2.11%` throughput; `+9.21%` tok/s is specific to hot shared-prefix traffic.

## Validation

Buildkite CI runs `test_attention.py` only on B200 (SM100), with no A100 (SM80) lane. Validated on NVIDIA A100 80 GB PCIe (CUDA 13.0, PyTorch 2.14.0+cu130, Triton 3.8.0, commit `bd872c5426`):

- **Lint:** `ruff format --check` (`4 files already formatted`) and `ruff check` (`All checks passed!`).
- **Unit tests:** `pytest -v tests/models/inkling2/test_attention.py` → **`121 passed, 41 skipped`** (covers 1/4/16-split prefill oracle with `shear_rel_logits` sentinels, `page=16/64`, non-contiguous `gate`/`sinks`, empty batch, `block_d=32` CUDA graph replay, all-`-inf` bias, `VLLM_BATCH_INVARIANT`, `G=128`, and mixed decode+prefill with real `Inkling2Attention` / `Inkling2AttentionMetadata` / KV cache layout).
- **Offline PTX non-regression:** `18/18` exact 64-hex SHA-256 PTX matches vs `main` across `sm_90`/`sm_100`/`sm_120` (`mode=0/1/2`, `window=0/1024`).
- **Live A100 `vllm serve` (`Inkling-2-Mini`, `131K`, DSpark, commit `bd872c5426`):** `798,003` KV tokens (`6.09x`), 2/2 NIAH passed (`21,850` & `43,662` tok), cold/warm prefix cache exact match (`391`, `+704` hit tok), multimodal + `inkling` tool calling passed, `mean_acceptance_length = 2.935`, bit-exact `PPL = 11.023485`.

## Details

- **Folding into `ops/attention_sm90.py`:** An earlier revision (`2aa4e760fa`) isolated SM80 in a separate `attention_sm80.py` file, which duplicated ~350 lines of kernel boilerplate. Folding it behind `IS_SM80: tl.constexpr = False` inside `ops/attention_sm90.py` cuts the diff substantially while keeping `18/18` non-SM80 PTX hashes identical (happy to split back out if preferred).
- **Kernel & planner:** Coalesced `[BLOCK_N, D]` `K` loads, scalar `block_table` lookup when `PAGE % BLOCK_N == 0`, two-phase `WINDOW == 0` loop skipping masks/`rel_logits` for `dist >= E`, A100 `sm80_launch_config`, and `plan_triton_prefill_splits` (`{1, 2, 4, 8, 16}` capped at 256 MiB workspace when full-attention CTAs `< 90%` of SMs, fusing gate/sink on single split and reusing `_rel_decode_combine_kernel` on multi-split).
- **AI assistance:** GitHub Copilot was used for implementation, profiling, and testing; all code, tests, and live A100 runs were reviewed and verified by hand.

<details>
<summary> Pull Request Checklist </summary>

- [x] I used vLLM's `/pr-checklist` skill. (Mandatory for agents, optional for humans).
- [x] AI assistance was used during the creation of this PR.

- [x] **Design Fit:** Minimizes impact on core components, reuses existing functionality, and justifies added complexity.
- [x] **Testing and Validation:** Validates the change and ensures any added tests are meaningful and reliable, with CI coverage or documented CI resource constraints and validation performed outside CI.
- [x] **Code Quality and Style:** Keeps code and comments clear and concise, and updates relevant documentation and examples.
- [x] **Pull Request Contents:** Includes a brief summary and relevant links, supports claims with evidence, explains root causes and implementation trade-offs, and follows the contributing guide.
</details>
