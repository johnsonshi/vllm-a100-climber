# SM80 (NVIDIA A100 80 GB PCIe) Inkling 2 Mini Playbook

## Hardware Reference (A100 80 GB PCIe — `Standard_NC24ads_A100_v4`)
- Compute Capability: **SM 8.0** (108 SMs, 40 MB L2 cache, 164 KB max opt-in shared memory/SM).
- Peak HBM2e bandwidth: **~1,935 GB/s** (80 GB PCIe) / **~1,555 GB/s** (40 GB PCIe). Measure real `memcpy` ceiling via `nvidia-smi`/torch copy.
- Peak BF16 Tensor Core: **312 TFLOPS** (FP32 accumulate, `mma.sync.aligned.m16n8k16`).
- **Not available on SM80:** TMA (`cp.async.bulk`), WGMMA, tcgen05, thread-block clusters, NVLink multicast (`MNNVL`), PDL (`griddepcontrol`), native `fp8e4nv` PTX `cvt.rn.f16x2.e4m3x2`.
- **Available on SM80:** `cp.async.cg` (16-byte global->shared async copy), BF16/FP16/TF32 Tensor Cores, warp-level `shfl`, cooperative grid launches (`<= 108` resident CTAs per SM occupancy).

## Inkling 2 Mini Architecture Map (`vllm/models/inkling2/`)
- 24 physical layers: prelude (0–5), loop core (6–17, **3 passes**), coda (18–23) -> **48 layer visits/token**.
- Hidden size `D = 2304`, intermediate `2304`, 24 query heads / 8 KV heads (`head_dim = 128`, `G = 3`), `d_rel = 16`, `rel_extent = 1024`, sliding window `1024` (20 local + 4 full layers -> 8 full KV caches + 40 SWA KV caches + 48 conv-state caches).
- 128 routed experts (top-8): NVFP4 (layers 0–19) + MXFP8 (layers 20–23), running through `HummingExperts` (`ops/moe_sm90.py`) with BF16 activations on SM80.
- Looped message controllers (`loop.py`): rank-64 controllers on passes 2–3 (48 `blend()` calls/step).
- DSpark speculator (`dspark.py`, `speculator.py`): 3-layer block drafter (`k = 7`, block size 8) + sequential 7-step rank-64 recurrent Markov head over 201,024-vocab LM head.

## Verified Campaign Outcomes (2026-11 — Shipped Upstream)
1. **Part 1 — `vllm-project/vllm#70581` (`opt/sm80-fp8-kv`):** Exact-SM80 software FP8 (E4M3FN) KV cache + verified A100 80 GB recipe docs (`recipes/models/thinkingmachines/Inkling-2-Mini.yaml`).
   - FTZ-safe pure-`uint32` single-rounded FP32→E4M3FN encoder (`_fp32_to_e4m3_sw` in `sconv.py`) + packed `uint16` `2^-8` scale-folded PTX decoder with 3-op predicate-free SIMD NaN fixup (`add.u32 / and.b32 / or.b32` -> `0x7F80`/`0xFF80`) and fused `cvt.rn.bf16x2.f32` in `attention_sm90.py`.
   - `BLOCK_M` capped at `64` (`group <= 64`), `num_stages=1` cuts SM80 SW-FP8 prefill spills by 82.7%/86.1% (`11,360/11,740 B -> 1,964/1,632 B`).
   - Keeps DSpark draft KV in BF16 on SM80 (`Inkling2DSparkSpeculatorConfig`), boosts 262K DSpark extensible KV capacity **+58.2%** (`1.07M -> 1.69M` tokens, `6.45x`), fixes failing A100 `test_core_ops.py` FP8 test, `1.20x–1.26x` batched decode/verify NCU, 24/24 SM90/100/120 PTX byte-identical, WikiText-2 PPL `12.73 -> 12.70`.
   - `sm_80` vs `sm_86`/`sm_87` `ptxas`/`cuobjdump` audit proved `ALL_PTX_IDENTICAL=False`, `ALL_SASS_IDENTICAL=False` (SM86/87 spill `40/40 B` & `4/4 B` where SM80 has `0/0 B`, plus 100 KB vs 164 KB smem cap) → strictly exact SM80 only!
2. **Part 2 — `vllm-project/vllm#70582` (`opt/sm80-rel-attention`):** Isolated exact-SM80 BF16/FP16 Triton relative-bias attention (`ops/attention_sm80.py`) & split-KV prefill (`plan_triton_prefill_splits` + `rel_prefill_attention`).
   - Coalesced `K` loads along `D`, `SINGLE_PAGE` scalar `block_table` lookup, two-phase `WINDOW == 0` interior loop, SM80 per-regime tiling, fused `MODE_GATED` single-split prefill (`_gate_sink_kernel` `240 -> 0` calls), and power-of-two split-KV prefill (`{1,2,4,8,16}`).
   - Leaves `_rel_attention_kernel` in `ops/attention_sm90.py` 100% untouched (18/18 SM90/100/120 full SHA-256 PTX digests identical).
   - `prefix_128_64k` forward **1.92x** (`-47.81%`), `verify_c16_full` NCU **1.16x** (`4.18M -> 0` local-mem sectors), NSYS `_rel_attention` **-45.4%**, DSpark hot-prefix `prefix32k` **+9.21% tok/s**, `0.0` teacher-forced logprob diff.

## Rejected / SOL-Bound / Already-Claimed Targets (Do Not Re-Investigate Without Structural Change)
- **Triton `conv_mix` prefill & decode (`ops/conv_mix.py`):** Unfused runs 9 conv CTAs + Q `attn_res` CTAs in parallel; fusing serialized Q (`0.93x` / `0.62x` slower).
- **2D `attn_res` (`ops/attn_res.py`):** Already at kernel launch floor (`1.00x`).
- **1-CTA `_qr_rel_kernel`:** `RelOut` BF16 write is already **91% A100 store BW SOL** (`~0.45%` E2E — below 2% bar).
- **`_swiglu_kernel` & `_combine_kernel`:** Already **95% / 92% A100 HBM SOL**.
- **Prefill loop controller fusion (`ops/loop.py`):** Kernel `1.39x`, but 4-arm thermal-controlled E2E was only `-0.73%` (`prefill_4k`) / `-0.23%` (`prefill_8k`); small-batch decode fusion (`M <= 256` on SM8x/SM90, fixing cuBLAS split-K BF16 rounding misses `40% -> <=3%`) is already covered by upstream `#70530`.
- **SM8x low-M projections & fused router:** Already covered by upstream `#70269`.
- **DSpark greedy divergence (`#70267`), short-conv same-step prefix-hit race (`#70043`), & batch invariance:** Already covered by upstream `#70471` (DSpark), `#70473` (`SlidingWindowManager(same_step_hits=False)` deferring same-step sibling hits on Inkling 2 conv state, restoring `[prompt]*5` bitwise reproducibility `26/50 -> 50/50`), and `#70529` (Inkling 2 batch invariance across A100/H100/B200).
- **Runtime Triton JIT warmup warnings:** Already covered by upstream `#69976`.
- **Large `--max-num-batched-tokens 8192` in A100 recipe:** Halves reported KV capacity (`1,069K -> 539K`) due to upstream conv-state padding bug `#69715` (keep default `2048` until `#69715` / `#69444` lands).
- **Remaining future A100 candidates (check upstream first; see `skills/upstream-pr-discovery-playbook.md`):** (1) DSpark 7-step recurrent Markov head fusion (`dspark.py` / `speculator.py`), (2) composing `_load_fp8_kv_sm80` into `ops/attention_sm80.py` + `fp8_kv`-aware `plan_triton_prefill_splits` once `#70581` & `#70582` merge.
