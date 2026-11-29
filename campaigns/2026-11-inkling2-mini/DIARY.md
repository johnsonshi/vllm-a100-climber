# Engineering Diary: 2026-11-inkling2-mini

## 2026-11-28 — Pre-Run Audit
- Confirmed both cluster GPU nodes are single-GPU A100 80 GB PCIe instances (`TP=1` per node, local NVMe prepped at `/mnt/nvme`).
- Confirmed active upstream PRs to avoid duplicating: `#70269` (SM80/86 low-M BF16 projections + SM86-only fused router), `#70466` (SM120 prefill controller fusion), `#69711` (SM90 prefill attention `block_m=64`), `#69486` (SM90 FP8 KV cache), `#70154` (opt-in INT8 DSpark), `#69444` (conv-state KV over-reservation), `#70034` (split-KV floor), `#69976` (startup JIT warmup), `#69288` (`max_ctas` bucketing).
- Scaffolded `vllm-a100-climber` with leak-check hooks, ACR token+scope-map deploy flow, GPU monitor, CUPTI/SOL harness, offline PTX checker, and strict reviewer rubric.

## 2026-11-28 — Phase 1 Discovery & Wave 1/3 Execution

### Key Findings from Real-Weight A100 Profiling (`vllm bench forward --load-format auto`)
1. `_rel_attention_kernel` was the #1 unclaimed bottleneck: 64.6% of `prefix_hit_128_at_64k`, 47.9% of `prefix_hit_512_at_64k`, 29.1% of `decode_c16_8k`, 21.3% of `verify_c16_8k`, 16.5% of `decode_c1_64k`, 16.1% of `prefill_8k`. NCU exposed 255 regs/thread, 50,176 sectors of local spills, per-token `block_table` gathers on `PAGE=64`, masked `rel_logits` loads on 98.4% interior blocks, and `num_splits=1` prefill underfilling 108 SMs.
2. `test_core_ops.py::test_attention_prologue_stores_low_precision_kv_without_touching_padding[torch.float8_e4m3fn]` failed on `main` on A100 because SM80 lacks native `fp8e4nv` / `cvt.rn.f16x2.e4m3x2`.
3. Upstream `#70267` (DSpark greedy divergence) is already addressed under `VLLM_BATCH_INVARIANT=1` by open PR `#70471` — skipped to avoid duplication.

### Hardware & Methodology Lessons Learned
- **A100 300W thermal throttling:** Back-to-back heavy prefill runs drop SM clocks `1305 -> 1245 MHz` (~2.1% drift). Every E2E claim MUST use 4-arm interleaved `base / cand / cand / base` on the same GPU. This discipline caught and rejected the prefill loop controller fusion (`-0.73%` / `-0.23%` E2E, below 2% bar).
- **Strict Maintainer Reviewer value:** Fresh subagent reviews caught genuine blocking bugs before fork submission:
  - PR #1: missing `m_safe` NaN guard on all-`-inf` interior tiles; `G=128` divide-by-zero when capping `BLOCK_M=64`; `is_device_capability_family(80)` matching SM89 (fixed to exact `is_device_capability(80)`); self-oracle test replaced with independent pure-PyTorch oracle.
  - PR #2: `0x7F`/`0xFF` E4M3 NaNs decoding to ±480 (fixed in packed SM80 PTX via `abs.f32 > 1.75 -> qNaN` with +13% faster throughput than 16-bit selp); `is_device_capability_family(80)` inadvertently enabling SM89 double-rounding risk (restricted to `cap.major == 8 and cap.minor < 9`); unsafe `K.dtype == uint8` dispatch colliding with `#69486` on Hopper (replaced with explicit `SW_FP8` / `STORE_FP8_SW` constexpr flags, default `False`, yielding 24/24 byte-identical PTX bodies on SM90/SM100/SM120).
- **Negative results cleanly dropped (anti-slop discipline):** Triton prefill `conv_mix`, Triton decode `conv_mix_row`, 2D `attn_res`, 1-CTA `_qr_rel_kernel` (already 91% store BW SOL), `_swiglu_kernel` (95% SOL), `_combine_kernel` (92% SOL), and prefill loop controller fusion (`-0.73%` / `-0.23%` E2E).

### Graduated / Verified Deliverables (Fork-Only Draft PRs, Zero Upstream Pushes)
- **PR #1 (`opt/sm80-rel-attention`)**: Triton relative attention + exact-SM80 fused/split-KV prefill.
- **PR #2 (`opt/sm80-fp8-kv`)**: Ampere (SM80/86/87) FP8 E4M3 KV cache (`+44.4%` / `+49.2%` KV capacity up to 1.22M tokens on 1× A100 80 GB, fixes failing `main` FP8 unit test, 24/24 byte-identical Hopper/Blackwell PTX).
- **PR #3 (`docs/inkling2-mini-a100-recipe`)**: Verified A100 80 GB deployment guide in `recipes/models/thinkingmachines/Inkling-2-Mini.yaml` (JSON-schema validated + live 262K-context verified; fork draft PR #1).

## 2026-11-28 (Pass 2) — Extensible KV Cache (`--gpu-memory-utilization` Unset), Deep NCU/NSYS Hill-Climb & Warning Audit
- **Full vLLM 0.34+ warning audit:**
  - Unsetting `--gpu-memory-utilization` eliminated the `extensible_kv_cache.py:669` warning and reclaimed ~6.2 GiB of VRAM (+121K KV tokens on 262K DSpark: `947K -> 1,069K` BF16, `1.69M` FP8!).
  - Verified why `--max-num-batched-tokens` stays at default (`2048`) in recipes: bumping it to `8192` removes `[vllm.py:2483]`/`[encoder_cache_manager.py:456]` warnings but halves reported KV capacity (`1.07M -> 539K`) due to upstream conv-state padding bug `#69715`.
  - Documented why `vllm bench forward` on `prefill_4k`/`prefill_8k` hits PyTorch's extensible-KV cap during `capture.py`'s extra `eager.clone()` (use `--kv-cache-memory-bytes 42949672960` for those two cases; leave unset for decode/prefix/DSpark forward and all `vllm serve` runs).
- **Major PR #2 NCU & PTX breakthrough:**
  - Discovered two huge things: (1) synthetic `vllm bench forward` `+1.1 ms` slowdown on `decode_c16_8k` was 100% MoE `humming` expert-routing drift on random KV data, while `_rel_attention_kernel` itself was `-836 us` faster; (2) `ncu`'s default `--clock-control base` artificially slows SM-bound software FP8 unpack by 29% (`1095 MHz`) while leaving HBM2e at full `1512 MHz` — `--clock-control none` is essential for fair compute-vs-memory comparisons.
  - Replaced scalar 6-op NaN check in `_load_fp8_kv_sm80` with a **2-op predicate-free integer SIMD NaN fixup** (`add.u32 n, m, 0x00800080; and.b32 n, n, 0x40004000; or.b32 f16x2, f16x2, n;` -> exact FP16 quiet NaN `0x7F80`/`0xFF80`). Boost-clock NCU confirmed **1.26x** on `decode_c16_full` & `decode_c32_full`, **1.20x** on `verify_c16_full` (eliminating 4.18M local spill sectors), **98 passed** tests, and **24/24** exact byte-identical Hopper/Blackwell/SM120 PTX instruction bodies.
- **PR #1 boost-clock NCU + Nsight Systems + extensible-KV disjoint-warmup re-verification:**
  - NCU caught a 3.1 us local-decode regression (`163 -> 198` regs) from trying `BN=64 s=3` on local `block_m=16`; reverted immediately so all 4 NCU shapes show 0 regressions (`verify_c16_full` `4.18M -> 0` local spills, `decode_c16_full` 88.95% DRAM SOL).
  - `nsys` confirmed `_rel_attention_kernel` dropped `-45.6%` (`262.53 -> 142.84 ms`) and `_gate_sink_kernel` dropped `240 -> 0` calls.
  - Disjoint-warmup extensible-KV 8-arm serving showed clean wins across all 7 workloads (incl. `c=64` `-7.70%` TPOT, DSpark `prefix32k` **+9.14%** tok/s, DSpark `c=16` **+2.16%** tok/s, `0.0` teacher-forced logprob diff across 242 tokens).

## 2026-11-29 (Passes 3–4) — Exact SM80 Isolation, PTX/SASS Audit & 4/4 Strict Reviewer Approvals
- **`sm_80` vs `sm_86` vs `sm_87` Assembly Audit (`triton.compile` + `ptxas -v` + `cuobjdump --dump-sass`):**
  - Disassembled all 7 PR #2 kernel variants across all three Ampere targets (21 binaries total): `ALL_PTX_IDENTICAL=False`, `ALL_SASS_IDENTICAL=False`, with `sm_86`/`sm_87` spilling `40/40 B` (`rel_attn_m1_bm16_bn128_w1024`) and `4/4 B` (`attn_prologue_dyn1`) where `sm_80` has `0/0 B` spills. Scoped both PR #1 and PR #2 strictly to exact SM80 (`cap == (8, 0)` / `is_device_capability(80, device_id=...)`).
- **PR #1 architectural isolation (`ops/attention_sm80.py`):**
  - Extracted the SM80 BF16/FP16 kernel cleanly into `vllm/models/inkling2/nvidia/ops/attention_sm80.py`, leaving `_rel_attention_kernel` in `ops/attention_sm90.py` 100% untouched (**18/18** full 64-hex SHA-256 PTX digests byte-identical across SM90/100/120).
  - Fixed all reviewer-flagged edge cases & test defects: prefill-only `query_lens_cpu` planning, device-local capability checks, ROCm-safe `requires_native_e4m3`, CPU-safe CUDA skip guards on planner tests, 16-split uneven long-context oracle, CUDA graph replay, and `sl=512` `-inf` exact zero/neg-inf check (`131 passed` on both A100 nodes).
  - Re-ran revision-bound NCU (`1.16x` verify, `1.63x` prefix_128_64k), NSYS (`-45.4%` rel-attn, `240 -> 0` `_gate_sink_kernel`), 7-case 4-arm forward (`1.92x` `prefix_128_64k`, `1.22x` `prefix_512_64k`, 7/7 wins), 8-arm full-warmed serving (0 post-warmup JIT warnings on all 4 candidate arms, DSpark `prefix32k` `+9.21% tok/s`, DSpark `prefill8k` `-1.09% TPOT`), and bit-exact correctness (`4/4` greedy, `0.0` logprob diff).
- **PR #2 strict fixes & matched DSpark re-verification:**
  - Extended `Inkling2DSparkSpeculatorConfig` to keep DSpark draft KV in BF16 on SM80 (cutting DSpark `c=16` TPOT overhead to `+1.40%` while maintaining `mean_acc_len = 2.995` vs BF16 `2.967`), added symmetric `uint8` rejection, device-local `device_id`, `G > 64` guard, bit-exact `float32` prologue & `G=128` tests, mutated `block_table` CUDA graph replay, NaN sign check, and ROCm/SM86/CPU-safe markers (`101 passed` on both A100 nodes; **24/24** Hopper/Blackwell/SM120 PTX byte-identical; matched 262K DSpark capacity `+58.2%` to `1,691,075` tokens).
- **Multi-pass fresh strict reviews:** Both PR #1 (`98a1e9937d`) and PR #2 (`aa7cd48b6c`) cleared fresh independent `code-review` + `rubber-duck` maintainer audits with **4/4 `APPROVE`**. Both A100 pods swept clean (`0 MiB` VRAM).
