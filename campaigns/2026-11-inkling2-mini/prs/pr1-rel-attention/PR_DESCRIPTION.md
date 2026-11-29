<!-- markdownlint-disable -->

## Overview

**Part 2 of 2 — Inkling 2 on NVIDIA A100 (SM80) series** (both parts are independent and reviewable standalone; advances #69156):
- **Part 1 (#70581):** Enable opt-in FP8 (E4M3) KV cache on SM80 (+44–58% extensible KV capacity; fixes failing A100 FP8 prologue test on `main`) + verified NVIDIA A100 80 GB deployment guide in `recipes/models/thinkingmachines/Inkling-2-Mini.yaml`.
- **Part 2 (this PR):** Isolate & optimize SM80 BF16/FP16 Triton relative-bias attention (`ops/attention_sm80.py`) and split-KV prefill (`1.92×` `128@64K` cached-prefix forward; eliminates 4.18M local-memory sectors on DSpark verify).

Add an isolated, exact-SM80 (tested on NVIDIA A100 80 GB) Triton relative-bias attention kernel (`vllm/models/inkling2/nvidia/ops/attention_sm80.py`) and SM80 fused/split-KV prefill path for Inkling 2, while leaving `_rel_attention_kernel` in `ops/attention_sm90.py` untouched for Hopper, Blackwell, and SM12x.

**Related upstream PRs and issues:**
- **Advances** #69156 — Ampere/Ada (SM80/86/89) support tracking issue for Inkling 2 Mini.
- **Complementary to** #69711 (Hopper SM90 prefill tile tuning), #70034 (split-KV decode for large full-layer batches), #70269 (SM8x low-M linear/router kernels), #70530 (SM8x/SM90 loop controller fusion), and #69486 (Hopper SM90 FP8 KV).
- **Respects** #70529 — batch-invariance determinism (split-KV prefill automatically disables under `VLLM_BATCH_INVARIANT`).
- **Unrelated to** #69976 — startup Triton JIT warmup for Inkling 2 serving shapes.

## Claims

- **Long-context cached-prefix forward speedup (A100 80 GB, real Inkling-2-Mini weights, `VLLM_GPU_SYNC_CHECK=error`):**
  - 128 new tokens over a 64K cached context (`prefix_128_64k`): **73.45 ms → 38.33 ms (−47.81%, 1.92×)**; `512@64K`: **101.70 ms → 83.69 ms (−17.71%, 1.22×)**; all 7 tested decode, DSpark (speculative-decoding) verify, and cached-prefix forward shapes improved (−0.57% to −47.81%).
- **Kernel-level efficiency (single-launch Nsight Compute `--clock-control none` & Nsight Systems):**
  - Synthetic DSpark verify (`16×8@8K`): **408.5 µs → 351.5 µs (1.16×)**, eliminating local-memory traffic (`2,834,432 / 1,345,536 → 0 / 0` sectors); Nsight Systems end-to-end `128@64K` trace reduces relative-attention kernel time **−45.4%** (`261.90 → 143.09 ms`) and removes all `240` separate `_gate_sink_kernel` launches.
- **End-to-end serving & exactness (A100 80 GB, `--gpu-memory-utilization` unset):**
  - Synthetic hot shared-prefix 30.6K-token serving (`c=1`): median time-to-first-token (TTFT) **−15.58%** without DSpark (`+2.85%` tok/s) and **−16.23%** with DSpark (**+9.21% tok/s**). Fresh 7.6K prefill (`c=1`): median TTFT **−1.76% / −1.78%**, throughput **+1.41% / +1.28%**.
  - Teacher-forced prompt logprobs match baseline with **0.0** max/mean abs diff across 242 tokens (`PPL 11.023485 → 11.023485`) and `4/4` exact greedy outputs.
- **Scope, non-SM80 isolation & tradeoffs:**
  - `_rel_attention_kernel` in `ops/attention_sm90.py` is unchanged; **18/18 sampled, metadata-stripped** offline PTX compilations across `sm_90`, `sm_100`, and `sm_120` match full SHA-256 digests (non-SM80 hardware was not live-tested).
  - **Tradeoffs / caveats:** introduces a ~437-line SM80-only kernel file (rationale in **Details**); `+9.21%` serving gain is on a synthetic *hot shared-prefix* workload and one baseline serving arm per mode logged 1–2 residual Triton JIT warnings (#69976) while candidate arms logged 0; on concurrent DSpark `c=16` (3.8K prompts), baseline TTFT p50 had wide arm-to-arm variance (`2,585` vs `1,647 ms`) and candidate median inter-token latency (ITL) was higher on both arms (`154.01, 163.33 ms` vs baseline `109.52, 117.06 ms`, `+40.06%`) despite faster median end-to-end latency (E2EL, `−2.14%`) and higher throughput (`+2.11%`).

## Validation

### CI Coverage & Test Summary

Upstream Buildkite CI (`.buildkite/test_areas/models_basic.yaml`) runs `tests/models/inkling2/test_attention.py` only on **B200 (SM100)** (`inkling-unit-tests-b200`); the optional DGX Spark (`inkling2-sm12-tests`) lane runs a filtered subset of `test_core_ops.py`/`test_moe.py`/`test_model.py` and does not run `test_attention.py`, and there is **no A100 (SM80) CI lane**. All SM80 unit tests, profiler runs, forward benchmarks, serving benchmarks, and correctness checks were therefore executed directly on two independent **NVIDIA A100 80 GB PCIe** systems (CUDA 13.0, PyTorch 2.14.0+cu130, Triton 3.8.0, `vllm/vllm-openai:nightly`; published commit `3ee9f618ff` rebased onto `87d2ad0e7e`, tree `68ee01b284db68f29db516b0953794b454f201b3`).

- **Lint & formatting (all 5 modified/added files):** `ruff format --check` (`5 files already formatted`) and `ruff check` (`All checks passed!`).
- **Unit tests** (testing 1/2/4/8/16-split prefill against `_ref_attention` with NaN/`-inf` sheared sentinels, non-contiguous `gate`/`sinks`, mixed decode+prefill with real `Inkling2Attention`/`Inkling2AttentionMetadata` and real `(blocks, kv_heads, page, 2*D)` cache layout, `num_actual_tokens=0`, `block_d=32` combine, CUDA graph mutated-input replay, all-`-inf` bias at `sl=512`, `VLLM_BATCH_INVARIANT`, and `G=128`):
  ```text
  $ pytest -v tests/models/inkling2/test_attention.py
  # A100 host A (latest commit 3ee9f618ff):
  ================== 131 passed, 41 skipped in 63.24s (0:01:03) ==================
  # A100 host B (verified on pre-rebase identical kernel tree f54fe32b):
  ================= 131 passed, 41 skipped, 3 warnings in 52.82s =================
  ```
  *(The 41 skipped tests are SM89+/SM90+ native FP8/FA4 tests.)*

### Headline Forward-Pass Results (Real Weights, `VLLM_GPU_SYNC_CHECK=error`, 2× Base / 2× PR Interleaved)

Executed with `--gpu-memory-utilization` unset (vLLM 0.34+ default extensible KV cache; 0 warnings, 0 sync errors):

| Workload | Base Mean (2 arms) | PR Mean (2 arms) | Speedup / Delta |
|---|---:|---:|---:|
| `prefix_128_64k` (`128@65536`) | 73,451.0 µs (`73,529.3`, `73,372.7`) | **38,332.7 µs** (`38,288.9`, `38,376.4`) | **−47.81% (1.92×)** |
| `prefix_512_64k` (`512@65536`) | 101,701.9 µs (`101,704.7`, `101,699.1`) | **83,694.1 µs** (`83,677.7`, `83,710.5`) | **−17.71% (1.22×)** |
| `verify_c4_8k` (`4×8@8192:7`, DSpark) | 20,311.8 µs (`20,304.4`, `20,319.2`) | **19,987.5 µs** (`19,977.2`, `19,997.7`) | **−1.60% (1.02×)** |
| `verify_c1_8k` (`1×8@8192:7`, DSpark) | 13,897.7 µs (`13,897.7`, `13,897.7`) | **13,741.1 µs** (`13,740.5`, `13,741.6`) | **−1.13% (1.01×)** |
| `verify_c16_8k` (`16×8@8192:7`, DSpark) | 32,649.5 µs (`32,632.8`, `32,666.1`) | **32,384.3 µs** (`32,359.4`, `32,409.1`) | **−0.81% (1.01×)** |
| `decode_c16_8k` (`16×1@8192`) | 16,559.1 µs (`16,557.6`, `16,560.6`) | **16,440.1 µs** (`16,438.3`, `16,441.9`) | **−0.72% (1.01×)** |
| `decode_c32_8k` (`32×1@8192`) | 23,350.5 µs (`23,344.6`, `23,356.4`) | **23,218.4 µs** (`23,221.8`, `23,215.1`) | **−0.57% (1.01×)** |

### Headline End-to-End Serving Results (Real Weights, Extensible KV, 2× Base / 2× PR Interleaved)

All three measured workloads (synthetic structured prompts; `prefix32k` uses a shared 30K-token hot prefix across warmup and timed prompts) were warmed prior to timing (`0` post-warmup JIT warnings on all 4 PR arms; `1–2` residual baseline JIT warnings on one base arm per mode, tracked in #69976). Means are computed from unrounded per-arm JSON values:

| Mode & Workload | Avg In Tok | TTFT p50 (ms): Base → PR | TPOT p50 (ms): Base → PR | E2EL p50 (ms): Base → PR | Output tok/s: Base → PR |
|---|---:|---:|---:|---:|---:|
| **No-DSpark `prefix32k`** (hot prefix, `c=1, n=16`) | 30,637 | `122.92` → **`103.77`** (**−15.58%**) | `9.02` → `9.01` (−0.09%) | `690.68` → **`671.21`** (**−2.82%**) | `92.34` → **`94.97`** (**+2.85%**) |
| **No-DSpark `prefill8k`** (`c=1, n=12`) | 7,634 | `812.09` → **`797.79`** (**−1.76%**) | `8.36` → `8.35` (−0.12%) | `1,071.05` → **`1,056.54`** (**−1.36%**) | `29.84` → **`30.27`** (**+1.41%**) |
| **No-DSpark `c16_4k`** (`c=16, n=32`) | 3,804 | `1,469.30` → **`1,454.91`** (**−0.98%**) | `53.23` → **`52.80`** (**−0.80%**) | `8,199.20` → **`8,155.08`** (**−0.54%**) | `242.66` → **`244.51`** (**+0.76%**) |
| **DSpark `prefix32k`** (hot prefix, `c=1, n=16`) | 30,637 | `121.05` → **`101.41`** (**−16.23%**) | `3.62` → `3.66` (+1.02%)¹ | `359.28` → **`335.34`** (**−6.66%**) | `175.79` → **`191.99`** (**+9.21%**) |
| **DSpark `prefill8k`** (`c=1, n=12`) | 7,634 | `813.02` → **`798.54`** (**−1.78%**) | `3.52` → **`3.48`** (**−1.09%**) | `923.40` → **`905.98`** (**−1.89%**) | `34.34` → **`34.78`** (**+1.28%**) |
| **DSpark `c16_4k`** (`c=16, n=32`) | 3,804 | `2,115.88` → `1,573.79` (−25.62%, high base variance)² | `40.92` → `40.86` (−0.15%) | `7,132.01` → **`6,979.05`** (**−2.14%**) | `265.97` → **`271.58`** (**+2.11%**) |

¹ *`DSpark prefix32k`: client median ITL improved `16.23 → 15.96 ms (−1.66%)` and wall duration dropped `5.83 → 5.33 s (−8.44%)`.*
² *`DSpark c16_4k`: baseline arms had wide TTFT p50 spread (`2,584.77` vs `1,646.99 ms`) vs tight PR arms (`1,558.85` vs `1,588.72 ms`), so −25.62% is not claimed as a steady-state TTFT gain; observed client ITL p50 rose `113.29 → 158.67 ms (+40.06%)` alongside faster mean-of-arm p99 TTFT (`−1.00%`), E2EL p50 (`−2.14%`), and total completion (`15.40 → 15.08 s`).*

### End-to-End Correctness (DSpark Enabled, Real Weights)

- **Live end-to-end verification on final commit `3ee9f618ff` (real `Inkling-2-Mini` weights, `131K`, `--gpu-memory-utilization` unset, DSpark enabled):** booted cleanly (`54.25 GiB`, `798,003` KV tokens / `6.09× @ 131K`); **4/4 exact** greedy match; **0.0** max/mean abs logprob diff across 242 paired tokens (`PPL = 11.023485` vs `11.023485`); DSpark `mean_acceptance_length = 2.835` on standalone correctness (`3.334` across serving + eval); **2/2 NIAH passed** (`21,850` & `43,662` tokens); cold/warm prefix cache exact match (`391`, `vllm:prefix_cache_hits_total` delta `+704` tokens); image input and `--tool-call-parser inkling` both passed.
- **GSM8K 5-shot sanity check** (`lm_eval --limit 250`, measured on an earlier equivalent build with `--gpu-memory-utilization 0.90`): strict-match `0.832` (base) vs `0.840` (PR); flexible-extract `0.812` vs `0.836`.

<details>
<summary>Reproducible commands (lint, pytest, NCU probe, NSYS, forward, serving) & detailed NCU/NSYS/PTX tables</summary>

#### Commands

```bash
# Lint & unit tests (run in vLLM's uv venv or container environment):
ruff format --check vllm/models/inkling2/nvidia/attention.py vllm/models/inkling2/nvidia/ops/attention.py vllm/models/inkling2/nvidia/ops/attention_sm80.py vllm/models/inkling2/nvidia/ops/attention_sm90.py tests/models/inkling2/test_attention.py
ruff check vllm/models/inkling2/nvidia/attention.py vllm/models/inkling2/nvidia/ops/attention.py vllm/models/inkling2/nvidia/ops/attention_sm80.py vllm/models/inkling2/nvidia/ops/attention_sm90.py tests/models/inkling2/test_attention.py
pytest -v tests/models/inkling2/test_attention.py

# Forward benchmarks (non-DSpark & DSpark verify):
VLLM_GPU_SYNC_CHECK=error vllm bench forward --model thinkingmachines/Inkling-2-Mini --load-format auto \
  --max-model-len 131072 --max-num-batched-tokens 8192 --max-num-seqs 64 --kv-len-jitter 0 --iters 8 --samples 4 \
  --case decode_c16_8k=16*1@8192 --case decode_c32_8k=32*1@8192 --case prefix_128_64k=128@65536 --case prefix_512_64k=512@65536

VLLM_GPU_SYNC_CHECK=error vllm bench forward --model thinkingmachines/Inkling-2-Mini --load-format auto \
  --max-model-len 131072 --max-num-batched-tokens 8192 --max-num-seqs 64 \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7}' --kv-len-jitter 0 --iters 8 --samples 4 \
  --case verify_c1_8k=1*8@8192:7 --case verify_c4_8k=4*8@8192:7 --case verify_c16_8k=16*8@8192:7

# Nsight Systems trace on 128@64K cached-prefix forward:
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite=true -o nsys_out \
  vllm bench forward --model thinkingmachines/Inkling-2-Mini --load-format auto \
  --max-model-len 131072 --max-num-batched-tokens 8192 --max-num-seqs 64 \
  --kv-len-jitter 0 --iters 3 --samples 1 --case prefix_128_64k=128@65536
nsys stats --report cuda_gpu_kern_sum nsys_out.nsys-rep

# Nsight Compute single-launch kernel profile:
ncu --clock-control none --kernel-name "regex:_rel_attention(_sm80)?_kernel" --launch-skip 1 --launch-count 1 --csv \
  --metrics gpu__time_duration.sum,launch__registers_per_thread,launch__shared_mem_per_block_allocated,\
sm__warps_active.avg.pct_of_peak_sustained_active,dram__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__throughput.avg.pct_of_peak_sustained_elapsed,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,\
l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum \
  python3 ncu_probe_pr1.py decode_c16_full

# Serving server & literal warmup + hot-prefix client commands (omit --speculative-config for non-DSpark):
vllm serve thinkingmachines/Inkling-2-Mini --served-model-name inkling-2-mini --port 8019 \
  --max-model-len 131072 --max-num-seqs 64 \
  --reasoning-parser inkling --enable-auto-tool-choice --tool-call-parser inkling \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'

# Warmup all 3 shapes before timed runs (c=1 hot-prefix, c=1 8K, c=16 4K):
vllm bench serve --backend openai-chat --endpoint /v1/chat/completions --base-url http://127.0.0.1:8019 \
  --model inkling-2-mini --tokenizer thinkingmachines/Inkling-2-Mini \
  --dataset-name custom --dataset-path warm_prefix32k.jsonl --custom-output-len 16 --max-concurrency 1 --num-prompts 2
vllm bench serve --backend openai-chat --endpoint /v1/chat/completions --base-url http://127.0.0.1:8019 \
  --model inkling-2-mini --tokenizer thinkingmachines/Inkling-2-Mini \
  --dataset-name custom --dataset-path warm_8k.jsonl --custom-output-len 16 --max-concurrency 1 --num-prompts 2
vllm bench serve --backend openai-chat --endpoint /v1/chat/completions --base-url http://127.0.0.1:8019 \
  --model inkling-2-mini --tokenizer thinkingmachines/Inkling-2-Mini \
  --dataset-name custom --dataset-path warm_4k.jsonl --custom-output-len 16 --max-concurrency 16 --num-prompts 16

# Timed hot-prefix run:
vllm bench serve --backend openai-chat --endpoint /v1/chat/completions --base-url http://127.0.0.1:8019 \
  --model inkling-2-mini --tokenizer thinkingmachines/Inkling-2-Mini \
  --dataset-name custom --dataset-path timed_prefix32k.jsonl \
  --custom-output-len 64 --max-concurrency 1 --num-prompts 16 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99
```

*(Serving datasets are synthetic JSONL prompts padded with repeated English text to ~30.6K shared-prefix, ~7.6K unique, and ~3.8K unique input tokens; `--dataset-name random` with equivalent lengths/prefix sharing reproduces the same attention shapes.)*

#### Nsight Compute (`ncu --clock-control none`, single launch, synthetic tensors; GPU clocks not separately logged)

| Kernel Case (`s=1` on `prefix_128_64k`) | Build | Duration (µs) | Speedup | Regs/Thr | Smem (B) | Active Warps | DRAM % SOL | Local-Mem Sectors (ld/st) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `decode_c16_full` (`16×1@8K, s=5`) | `main` (`_rel_attention_kernel`) | 327.9 | — | 160 | 78,848 | 12.33% | 85.22% | 0 / 0 |
| `decode_c16_full` (`16×1@8K, s=5`) | **PR (`_rel_attention_sm80_kernel`)** | **317.0** | **1.03×** | 168 | **42,112** | **18.40%** | **88.14%** | 0 / 0 |
| `decode_c16_local` (`16×1@8K, W=1024, s=1`) | `main` (`_rel_attention_kernel`) | 59.5 | — | 163 | 78,848 | 7.46% | 61.31% | 0 / 0 |
| `decode_c16_local` (`16×1@8K, W=1024, s=1`) | **PR (`_rel_attention_sm80_kernel`)** | 59.6 | 1.00× | 163 | 78,848 | 7.45% | 61.10% | 0 / 0 |
| `verify_c16_full` (`16×8@8K, s=5`) | `main` (`_rel_attention_kernel`) | 408.5 | — | 255 | 82,944 | 12.29% | 71.26% | 2,834,432 / 1,345,536 |
| `verify_c16_full` (`16×8@8K, s=5`) | **PR (`_rel_attention_sm80_kernel`)** | **351.5** | **1.16×** | 255 | **50,304** | 12.33% | **81.14%** | **0 / 0** |
| `prefix_128_64k` (`128@64K, s=1`) | `main` (`_rel_attention_kernel`) | 5,406.9 | — | 255 | 82,944 | 12.50% | 2.67% | 26,624 / 26,624 |
| `prefix_128_64k` (`128@64K, s=1`) | **PR (`_rel_attention_sm80_kernel`)** | **3,325.1** | **1.63×** | 255 | 83,072 | 12.50% | **4.32%** | **1,024 / 1,024** |

#### Nsight Systems (`prefix_128_64k`, `nsys stats --report cuda_gpu_kern_sum`)

| Kernel | `main` (`3a0b7f12c`) | This PR (tree `f54fe32b`) | Change |
|---|---:|---:|---:|
| `_rel_attention_kernel` → `_rel_attention_sm80_kernel` | 261.90 ms (528 calls, avg 496.0 µs) | **143.09 ms** (528 calls, avg 271.0 µs) | **−45.4%** |
| `_gate_sink_kernel` | 13.37 ms (240 calls) | **0.00 ms (0 calls)** | **Eliminated** |
| `_rel_decode_combine_kernel` | 0.62 ms (192 calls) | 1.18 ms (216 calls, +24 split merges) | +0.57 ms |

#### Offline Cross-Arch PTX Verification (`sm_90`, `sm_100`, `sm_120`, 18/18 sampled variants)

```text
Normalization: strip lines starting with //, .file, .loc and trailing .section .debug_* blocks.
BASE_HEAD=3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d | CAND_TREE=f54fe32bad13c7c99b7295a3719bbeba8e1b77bb
  _rel_attention_kernel:sm100:*bf16:m0   sha256=7174c0c8f8fe249dc9a8b764fd3a39b5d18071db3c615b5fc1ab221b46280b1a match=True
  _rel_attention_kernel:sm100:*bf16:m1   sha256=293d8ca9cb8964bef7f4a2d1f1482e65c3ca0334619b9d4a45f24eba4bc63d78 match=True
  _rel_attention_kernel:sm100:*bf16:m2   sha256=c7e431399bf2cec7139a9ef3879a051b9afc4893cf515703a7285e33651fb36e match=True
  _rel_attention_kernel:sm100:*fp8e4nv:m0 sha256=896e194a5ef81d6361717e6410c7a3fbfef0b934e851fc35a75b0a237258cfe7 match=True
  _rel_attention_kernel:sm100:*fp8e4nv:m1 sha256=f855a47755f94a8b94235eb333402224b1ab5d698d45b4a891cb479a5adb0870 match=True
  _rel_attention_kernel:sm100:*fp8e4nv:m2 sha256=fd8d71a147a7f14f840c318d3d10da911f243fe789dda46737906ade697c5c9a match=True
  _rel_attention_kernel:sm120:*bf16:m0   sha256=5919a2a3d871da9e4e0f1cd39ad219a3973dd04a0a294ea1ba41349b1da007ac match=True
  _rel_attention_kernel:sm120:*bf16:m1   sha256=890e27bce7a42f9a3e0b0f0c9c56d6864ca716b011094fa289d62a1b0024e661 match=True
  _rel_attention_kernel:sm120:*bf16:m2   sha256=0c46c3a0c1e50e29458f9d6c6422d140c24d0aee2865651fb0293ed71397e5ed match=True
  _rel_attention_kernel:sm120:*fp8e4nv:m0 sha256=d5840e835ddb7915afbef0e7ab422d33ce70f59fedb4eb65ed435c2a03cbe3c7 match=True
  _rel_attention_kernel:sm120:*fp8e4nv:m1 sha256=b3399241752fd9f6e71d7d8bfbfd238564667854ee00399bbb7981c5dc4b23f8 match=True
  _rel_attention_kernel:sm120:*fp8e4nv:m2 sha256=5a13fbac16a604b7384691ea7f6d10b0d9ed81f40ed758781b0be8199a36c321 match=True
  _rel_attention_kernel:sm90:*bf16:m0    sha256=e2d0de9a4710c49b46a71ffe34ad16cd94b18f5965ad70a7837dd31ce4162052 match=True
  _rel_attention_kernel:sm90:*bf16:m1    sha256=c4dfee8084bd118432883baf73c97035080c3d306bba0f9f0d329fb6419acfe6 match=True
  _rel_attention_kernel:sm90:*bf16:m2    sha256=616658e5c7cb5195e48eadb1e03a2bd2dc1bd0c45598b2812f498aa3388a74b2 match=True
  _rel_attention_kernel:sm90:*fp8e4nv:m0 sha256=e1bd3bf2f4ea36def9a1fe3f10289e88b687e15ef82b0a8b2d136aa66d51daf8 match=True
  _rel_attention_kernel:sm90:*fp8e4nv:m1 sha256=0750537abd897f77a2fc46944a36cc94b89d3ca404d7f7e5a528ca57970becbd match=True
  _rel_attention_kernel:sm90:*fp8e4nv:m2 sha256=2905107067ec1f8aa6a1441d2d02bf817bdb237f0cee9835c7ec87364988ebf5 match=True
```

#### NCU Probe Script (`ncu_probe_pr1.py`)

```python
import sys, torch
from vllm.models.inkling2.nvidia.ops.attention import plan_decode_attention
from vllm.models.inkling2.nvidia.ops.attention_sm90 import (
    MODE_GATED, MODE_OUT_LSE, MODE_PARTIAL, rel_attention,
)

case = sys.argv[1]
torch.manual_seed(0); device = "cuda"
H, HKV, D, E, PAGE = 24, 8, 128, 1024, 64
if case == "decode_c16_full":
    reqs, ql, sl_v, win, splits, mode = 16, 1, 8192, 0, plan_decode_attention(False, 16, 1, H, HKV, 0), MODE_PARTIAL
elif case == "decode_c16_local":
    reqs, ql, sl_v, win, splits, mode = 16, 1, 8192, 1024, 1, MODE_GATED
elif case == "verify_c16_full":
    reqs, ql, sl_v, win, splits, mode = 16, 8, 8192, 0, plan_decode_attention(False, 16, 8, H, HKV, 0), MODE_PARTIAL
elif case == "prefix_128_64k":
    reqs, ql, sl_v, win, splits, mode = 1, 128, 65536, 0, 1, MODE_OUT_LSE
T = reqs * ql; bpr = sl_v // PAGE
q = torch.randn(T, H, D, device=device, dtype=torch.bfloat16)
kv = torch.randn(reqs * bpr + 4, 2, PAGE, HKV, D, device=device, dtype=torch.bfloat16)
rel = torch.randn(T + 128, H, E + 256, device=device, dtype=torch.bfloat16)
gate = torch.randn(T, H * D, device=device, dtype=torch.bfloat16)
sinks = torch.randn(T, H, device=device, dtype=torch.bfloat16)
bt = torch.arange(reqs * bpr, device=device, dtype=torch.int32).view(reqs, bpr)
sl = torch.full((reqs,), sl_v, device=device, dtype=torch.int32)
cu = torch.arange(reqs + 1, device=device, dtype=torch.int32) * ql
if mode == MODE_GATED:
    out = torch.empty(T, H * D, device=device, dtype=torch.bfloat16); lse = None
elif mode == MODE_OUT_LSE:
    out = torch.empty(T, H, D, device=device, dtype=torch.float32); lse = torch.empty(H, T, device=device, dtype=torch.float32)
else:
    out = torch.empty(splits, T, H, D, device=device, dtype=torch.float32); lse = torch.empty(splits, T, H, device=device, dtype=torch.float32)
for _ in range(2):
    rel_attention(
        q, kv[:, 0], kv[:, 1], out, lse, rel, gate, sinks,
        block_table=bt, cache_seqlens=sl, cu_seqlens_q=cu, max_query_len=ql,
        softmax_scale=D**-0.5, window=win, num_splits=splits, mode=mode,
    )
    torch.cuda.synchronize()
```

</details>

## Details

### Why This Does Not Duplicate an Existing PR

Checked all 100 open `vllm-project/vllm` PRs matching `"inkling"` plus targeted queries for `"attention_sm90"`, `"Inkling-2-Mini"`, and `"sm80"` / `"ampere"`:
- **#69711** tunes Inkling 2 Mini prefill tile selection on **Hopper (SM90)**.
- **#70034** adjusts split-KV **decode** planning for large full-layer batches (`plan_decode_attention`), orthogonal to our SM80 **prefill** split-KV planner (`plan_triton_prefill_splits`) and SM80 kernel.
- **#70269** (SM8x low-M linear/router kernels) and **#70530** (SM8x/SM90 loop controller fusion) optimize linear/MoE/loop ops, not relative-bias attention.
- **#69486** enables FP8 KV cache on **Hopper (SM90)**; **#70529** adds batch-invariance determinism across A100/H100/B200 (and our split planner explicitly disables splitting under `VLLM_BATCH_INVARIANT`); **#69181** optimizes sconv-state backing on **SM12x**; **#69976** addresses startup Triton JIT warmup.
No open PR found in those searches optimizes Inkling 2's Triton relative-bias attention or prefill dispatch on A100 (SM80).

### Motivation & Root Cause on A100

On A100 (SM80), Inkling 2 falls back to `ops/attention_sm90.py` (`_rel_attention_kernel`) for both decode and prefill, exposing four bottlenecks:
1. **Uncoalesced `K` loads:** `K + kv_ptrs[None, :] + offs_d[:, None]` puts the strided/paged `N` axis innermost instead of contiguous `D` (`stride(3) == 1`), blocking 128-bit coalesced vector loads.
2. **Per-token `block_table` gathers & masked interior bias loads:** Even on `PAGE=64` (where an entire `BLOCK_N=64` block sits in one KV page), every key lane gathers `block_table[keys // PAGE]`. On full-attention layers (`WINDOW == 0`), >98% of a 64K context has `dist >= E` (no causal mask and no relative bias), yet every block still evaluates masks and issues masked `rel_logits` loads.
3. **Verify register pressure & sub-optimal SM80 tiling:** On DSpark verify (`BLOCK_M=32, BLOCK_N=128`), `_rel_attention_kernel` hits 255 regs/thread with **4.18M local-memory sectors**.
4. **Underfilled prefill & unfused gate/sink:** Prefill runs with `num_splits=1` (`MODE_OUT_LSE`), allocating fp32 `out`/`lse` and launching `_gate_sink_kernel` separately. On a 128-token cached-prefix hit (`128@64K`), single-split prefill (`BLOCK_M=128`, `G=3`, 42 tokens/tile) launches only `ceil(128 / 42) × 8 = 32` CTAs across 108 A100 SMs (at most 29.6% of SMs occupied).

### Design Decisions & Tradeoffs

1. **Why isolate `ops/attention_sm80.py` (`+437` lines) instead of editing `_rel_attention_kernel` in-place?**
   - #69711 is actively modifying tile selection in `ops/attention_sm90.py` for Hopper. Without Hopper/SM120 hardware to live-test occupancy or register side effects of restructuring `_rel_attention_kernel`'s KV loop into two phases, isolating the SM80 BF16/FP16 kernel leaves `_rel_attention_kernel` untouched (18/18 sampled offline PTX hashes match across `sm_90`/`sm_100`/`sm_120`) and limits potential conflicts to a single 27-line dispatch hook in `rel_attention()`.
   - If maintainers prefer porting coalesced `K` and `SINGLE_PAGE` into `attention_sm90.py` once #69711 lands, the isolated module makes cherry-picking or consolidating straightforward.
2. **How each kernel optimization works:**
   - **Coalesced `K` + fused accumulator rescaling:** Loads `K` as `[BLOCK_N, D]` along contiguous `D`, computes `tl.dot(q, tl.trans(k))`, and folds `alpha` into `tl.dot(p.to(v.dtype), v, acc * alpha[:, None])`.
   - **`SINGLE_PAGE` (`PAGE >= BLOCK_N and PAGE % BLOCK_N == 0`):** Replaces `BLOCK_N`-wide `block_table` vector gathers with 1 scalar load per KV block — active on `block_size=64` whenever `BLOCK_N=64` (baseline already uses `BN=64` on `BM >= 64` prefill tiles, while `sm80_launch_config` lowers `BN` from `128 → 64` on `BM=16` full-attention decode and `BM=32` verify).
   - **Two-phase `WINDOW == 0` loop:** `fast_lim = min(n_bias_lo, n_safe_hi)` guarantees `keys < seqlen_k`, `dist >= 0`, and `dist >= E`, so `[0, fast_iters)` skips masking and `rel_logits` loads (passing dummy `(Q, rows)` keeps `rel_row`/`pos` out of the fast loop's live range); `[fast_iters, num_iters)` executes the masked/biased tail with `m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)`.
   - **Per-regime `sm80_launch_config`:**
     - `BM=32` (verify): `BN=64, warps=4, stages=3 (W=0) / 2 (W>0)` — observed `1.16×` NCU speedup with local-memory sectors `4.18M → 0`.
     - `BM=16` (decode): `BN=64, stages=3` on `W=0` halves smem (`78.8 → 42.1 KB`), lifting active warps `12.3% → 18.4%` (`1.03×`); `W>0` keeps `BN=128, stages=2` (`1.00×`).
     - `BM=64` fallback (`return block_m, 64, 4, 2`): matches the baseline `BM=64, BN=64, 4 warps, 2 stages` geometry.
     - `BM>=128` (prefill): `128, 64, 8, 3` on single-split `W=0`; drops to `64, 64, 4, 2` (guarded by `group <= 64`) on `window > 0` or `num_splits > 1` to double M-tiles and halve CTA footprint.
   - **Split-KV prefill planner (`plan_triton_prefill_splits` + `rel_prefill_attention`):** Activates only on full-attention SM80 prefills with batch `max_seqlen_k >= 2048` when single-split CTAs are `< 90%` of SMs (`base_ctas * 10 < num_sms * 9`), targeting `8×` SM waves capped by `256 MiB` `o_part` workspace (`2**28`, excluding the smaller `lse_part` buffer, matching `plan_attention`), `>= 32` KV blocks per split against batch `max_seqlen_k`, and power-of-two splits `{1, 2, 4, 8, 16}` (bounding the new prefill path's `_rel_decode_combine_kernel` `NUM_SPLITS`/`BLOCK_S` specializations to 4). Single-split prefill uses `MODE_GATED` directly (eliminating `_gate_sink_kernel`); multi-split uses `MODE_PARTIAL` + `_rel_decode_combine_kernel`.
   - **Observed speedup progression (not individual ablations):** Single-split `128@64K` NCU measures `1.63×` (combined kernel changes), `512@64K` single-split forward measures `1.22×` (combined kernel + fused gate/sink), and `128@64K` 16-split forward measures `1.92×`.
3. **Subtle implementation notes & limitations:**
   - **Exact SM80 gating with tensor-local `device_id`:** Uses `is_device_capability(80, device_id=...)` so SM86/SM87/SM89/SM90/SM100/SM120 are untouched.
   - **Mixed decode+prefill:** `plan_triton_prefill_splits` reads `prefill_max_q` from `md.query_lens_cpu[num_decodes:]` so an overstated batch `md.max_query_len` cannot suppress splitting, while `rel_prefill_attention` retains `md.max_query_len` at kernel launch (empty `m_tile` CTAs early-return cleanly on `first_tok >= q_len`, preserving CUDA-graph shape stability). *(Note: `test_triton_prefill_attention_mixed_decode_and_prefill` exercises the mixed `cu_seqlens_q` rebase at 300-token context; split-planning with overstated `max_query_len` is tested directly in `test_plan_triton_prefill_splits`.)*
   - **Workspace & bounds:** `rel_prefill_attention` slices `[:num_actual_tokens]` before allocating fp32 partials and zeroes `out[num_actual_tokens:]`; `md is None` (profile/dummy pass) zeroes output directly; `MODE == 2` uses `split.to(tl.int64)` to prevent `int32` offset overflow; DSpark draft (`rel_logits is None`) stays on `attention_sm90.py` (tiny 8-token draft attention).
   - **Interaction with SM80 FP8 KV (#70581):** `rel_attention_sm80` dispatches strictly on `key_cache.dtype in (torch.bfloat16, torch.float16)`. If combined with #70581, `plan_triton_prefill_splits` should account for FP8's `BLOCK_M=64` cap (or `_triton_prefill_attention` should gate on `not self.fp8_kv`) to avoid overestimating CTA underfill on FP8 prefill.
   - **Diff size:** `+677/−0` production lines across 4 files (`+437` `ops/attention_sm80.py`, `+27` `ops/attention_sm90.py`, `+143` `ops/attention.py`, `+70` `attention.py`); `+663/−8` test lines in `tests/models/inkling2/test_attention.py`.

### AI Assistance & Provenance Disclosure

AI assistance (GitHub Copilot) was used for implementation, profiling analysis, test authoring, and multi-pass review. All SM80 unit tests (131 passed; 41 SM89+/non-SM80 skipped), NCU/NSYS profiles, forward benchmarks, serving runs, and correctness evaluations were executed directly on NVIDIA A100 80 GB hardware; cross-architecture `sm_90`/`sm_100`/`sm_120` PTX checks were compiled offline via Triton. *(Runtime logs print wheel stamp `g70b67cf80` from the nightly wheel's static `_version.py` overlaid for precompiled extensions; published commit `3ee9f618ff` / tree `68ee01b284db68f29db516b0953794b454f201b3` is rebased onto `87d2ad0e7e` with identical production kernel code to the profiled A100 builds.)*

---

<details>
<summary> Pull Request Checklist </summary>

- [x] I used vLLM's `/pr-checklist` skill. (Mandatory for agents, optional for humans).
- [x] AI assistance was used during the creation of this PR.

- [x] **Design Fit:** Minimizes impact on core components, reuses existing functionality, and justifies added complexity.
- [x] **Testing and Validation:** Validates the change and ensures any added tests are meaningful and reliable, with CI coverage or documented CI resource constraints and validation performed outside CI.
- [x] **Code Quality and Style:** Keeps code and comments clear and concise, and updates relevant documentation and examples.
- [x] **Pull Request Contents:** Includes a brief summary and relevant links, supports claims with evidence, explains root causes and implementation trade-offs, and follows the contributing guide.
</details>
