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
1. **Part 1 — `vllm-project/vllm#70581` (`opt/sm80-fp8-kv`):** Ampere & Ada (SM80/SM86/SM89) opt-in FP8 (E4M3FN) KV cache + Ampere/Ada note in `recipes/models/thinkingmachines/Inkling-2-Mini.yaml`.
   - **Maintainer-simplified 6-op saturating RNE encoder (`_fp32_to_e4m3_sw` in `sconv.py`):** Clamps `bits & 0x7FFFFFFF` at `0x43E00000` (`448.0`, saturating Inf/NaN so `0x7F`/`0xFF` never enters the cache); normals rebias `127 -> 7` with RNE; subnormals (`< 2^-6`) add `16384.0` (`2^14`, whose FP32 ULP is `2^-9`, the exact E4M3FN subnormal step!) and subtract `0x46800000` — FTZ-safe hardware RNE rounding (including clean carry `0x07 -> 0x08`) in 2 ops instead of a 12-line integer shifter.
   - **Minimalist packed `uint16` PTX decode (`_load_fp8_kv` in `attention_sm90.py`):** Dispatches cleanly on `ptr.dtype.element_ty == tl.uint8` (`not current_platform.supports_fp8()`, zero extra `constexpr` flags) using 7 PTX instructions (`cvt/prmt/and/and/shr/or/mov`) without NaN fixup because the saturating encoder never writes `0x7F`/`0xFF`. Rescales `K` in Python (`softmax_scale *= 256.0`) and `V` on the 1D `[BLOCK_M]` softmax denominator (`denom = l_i * (1.0 / 256.0)`, 128× fewer multiplies than rescaling `[BLOCK_M, D]` output).
   - **Performance impact of inner-loop minimalism (`ncu --clock-control none`, A100 80 GB):** Dropping 3 integer NaN-fixup ops per KV byte-pair inside the inner K/V load loop cut another **8–9%** off kernel runtime: `decode_c16_full` `326.9 -> 235.5 us` (**`1.39x`**, up from `1.26x`), `decode_c32_full` `653.3 -> 477.3 us` (**`1.37x`**, up from `1.26x`), `verify_c16_full` `410.1 -> 315.2 us` (**`1.30x`**, up from `1.20x`, regs `255 -> 242`, `0/0` local-mem sectors). `BLOCK_M <= 64` + `num_stages=1` at `BLOCK_M=64` avoids 8-warp prefill spills.
   - **SM80 + SM86 + SM89 dispatch via platform capability predicates:** Uses `not current_platform.has_device_capability(90)` in `attention.py` and `not current_platform.supports_fp8()` in `sconv.py`/`attention_sm90.py` so SM80/SM86 take software E4M3 while SM89 takes native FP8. Community live testing on 2× A40 (SM86, TP=2) confirmed offline `ASTSource` `ptxas` spill deltas did not manifest as decode slowdowns (`+38%` KV capacity, `0–6%` faster decode, `1–2%` prefill delta).
   - **DSpark draft KV guard (`speculator_config.py`):** Enforced in `apply_options()` only (runs for both default and explicit `method="dspark"` across all archs).
   - **Flag-sensitive A100 KV capacity (`--gpu-memory-utilization` unset):** `+58.2%` (`1.07M -> 1.69M`, `6.45x` @ 262K, `mnbt=2048`, DSpark), `+49.3%` (`799K -> 1.19M` @ 131K, `mnbt=2048`, DSpark), `+44.4%` (`950K -> 1.37M` @ 131K, `mnbt=2048`, no DSpark), `+21.7%` (`384K -> 468K` @ 131K, `mnbt=8192`, no DSpark). `18/18` SM90/100/120 offline PTX SHA-256 identical; `(B200) Inkling` & `(MI355) Inkling` CI green.
2. **Part 2 — `vllm-project/vllm#70582` (`opt/sm80-rel-attention`):** Exact-SM80 BF16/FP16 Triton relative-bias attention fast path folded inside `ops/attention_sm90.py` (`IS_SM80: tl.constexpr = False`) & split-KV prefill (`plan_triton_prefill_splits` + `rel_prefill_attention`).
   - Coalesced `K` loads along `D`, `SINGLE_PAGE` scalar `block_table` lookup, two-phase `WINDOW == 0` interior loop, SM80 per-regime tiling, fused `MODE_GATED` single-split prefill (`_gate_sink_kernel` `240 -> 0` calls), and power-of-two split-KV prefill (`{1,2,4,8,16}`).
   - Preserves `18/18` SM90/100/120 full SHA-256 PTX digests byte-identical without duplicating 350 lines of kernel boilerplate into a separate file.
   - `prefix_128_64k` forward **1.92x** (`-47.81%`), `verify_c16_full` NCU **1.17x** (`408.5 -> 347.8 us`, `4.18M -> 0` local-mem sectors), NSYS `_rel_attention` **-45.4%**, DSpark hot-prefix `prefix32k` **+9.21% tok/s**, `0.0` teacher-forced logprob diff on 242 tokens (longer 3K prompts diverge slightly in BF16 accumulation, GSM8K preserved).

## Kernel Simplification & Craft Lessons (Distilled from Maintainer Refactors)
1. **IEEE-754 magic-constant rounding beats bit-twiddling loops:** Adding `2^(23 - subnormal_frac_bits)` (e.g., `2^14 = 16384.0` for E4M3FN's `2^-9` quantum) delegates subnormal RNE rounding and subnormal→normal carry to 1 hardware FP32 `FADD`, immune to CUDA FTZ!
2. **Never pay inner-loop ALU cost for unreachable corner cases:** If the encoder saturates Inf/NaN (`clamp(-448, 448)`), `0x7F`/`0xFF` can never exist in the KV cache. Removing 3 "defensive" NaN-fixup integer ops from `_load_fp8_kv` sped up full SM80 FP8 decode by **~9%** (`259.6 -> 235.5 us`) and saved 13 registers/thread on verify!
3. **Push power-of-2 rescaling to the smallest tensor rank:** Multiply K's `256.0` into scalar `softmax_scale` on the host, and divide V's `2^-8` into the 1D `[BLOCK_M]` softmax denominator `l_i * (1/256)` (`l_i >= 1.0`, zero underflow risk) rather than multiplying the 2D `[BLOCK_M, D]` output tile.
4. **Dispatch on existing tensor dtypes & platform predicates (`tl.uint8`, `supports_fp8()`) before adding `constexpr` plumbing:** Avoids extra kernel arguments and lets a single check cleanly cover SM80/SM86 (software) and SM89 (native).
5. **Distinguish offline `ASTSource` spill estimates from live hardware behavior:** Offline `ptxas` audits remain valuable for catching gross bugs, but when live SM86 hardware (e.g., 2× A40) confirms 0–6% faster decode and clean accuracy, prefer `not current_platform.supports_fp8()` over overly narrow `cap == (8, 0)` gates.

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
- **Remaining future A100 candidates (check upstream first; see `skills/upstream-pr-discovery-playbook.md`):** (1) DSpark 7-step recurrent Markov head fusion (`dspark.py` / `speculator.py`), (2) composing software E4M3 decode into the SM80 fast path of `ops/attention_sm90.py` + `fp8_kv`-aware `plan_triton_prefill_splits` + gating `is_sm80` off under `VLLM_BATCH_INVARIANT` once `#70581` & `#70582` merge.
