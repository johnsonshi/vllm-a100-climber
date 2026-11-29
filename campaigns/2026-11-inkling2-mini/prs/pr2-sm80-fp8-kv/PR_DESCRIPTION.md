<!-- markdownlint-disable -->

## Overview

**Part 1 of 2 — Inkling 2 on NVIDIA A100 (SM80) series** (both parts are independent and reviewable standalone; advances #69156):
- **Part 1 (this PR):** Enable opt-in FP8 (E4M3) KV cache on SM80 (+44–58% extensible KV capacity; fixes failing A100 FP8 prologue test on `main`) and add the verified NVIDIA A100 80 GB deployment guide to `recipes/models/thinkingmachines/Inkling-2-Mini.yaml`.
- **Part 2 (#70582):** Isolate & optimize SM80 BF16/FP16 Triton relative-bias attention (`ops/attention_sm80.py`) and split-KV prefill (`1.92×` `128@64K` cached-prefix forward; eliminates 4.18M local-memory sectors on DSpark verify).

Enable opt-in FP8 (E4M3FN) KV caching (`--kv-cache-dtype fp8` / `fp8_e4m3`) for Inkling 2 strictly on exact **SM80** (tested on NVIDIA A100 80 GB) via software E4M3FN encode/decode, keep DSpark draft KV cache in BF16 on SM80 (matching SM12x), fix the failing A100 FP8 prologue unit test on `main`, and document verified single-GPU A100 80 GB BF16/FP8 serving in `recipes/models/thinkingmachines/Inkling-2-Mini.yaml`.

**Related upstream PRs and issues:**
- **Advances** #69156 — Ampere/Ada (SM80/86/89) support tracking issue for Inkling 2 Mini.
- **Complementary to** #69486 (Hopper SM90 FP8 KV), #70099 (Hopper recipe), #69169 (Jetson Thor recipe), #70269 (SM8x low-M linear/router kernels), and #70530 (SM8x/SM90 loop controller fusion).
- **Avoids** #69199 — SM89 Triton FP32→FP8 double-rounding (SM89 excluded; single-rounded FP32→E4M3 encoder on SM80).
- **References** #69715 — conv-state admission padding when raising `--max-num-batched-tokens` (explains keeping default `2048` in the recipe).
- **Distinct from** #55173 — general Triton FP8 conversion helpers (still unmerged; self-contained here to support exact `2^-8` scale folding).

## Claims

- **+44.4% to +58.2% higher A100 80 GB extensible KV cache capacity** (matched `--gpu-memory-utilization` unset, 0 `gpu_memory_utilization` warnings; standard Inkling startup warnings such as `vllm.py:2483` / `encoder_cache_manager.py:456` / `speculator.py:325` appear identically on both BF16 and FP8):
  - `262K`, `max_num_seqs=32`, DSpark: **1,069,021 → 1,691,075 tokens (+58.2%, 4.08× → 6.45× @ 262K)**.
  - `131K`, `max_num_seqs=64`, DSpark: **798,521 → 1,192,060 tokens (+49.3%)**; without DSpark: **950,034 → 1,371,841 tokens (+44.4%)**.
- **Fixes failing SM80 FP8 unit test on `main` & numerically matches dequantized FP8 (`atol=0, rtol=0`):**
  - `test_attention_prologue_stores_low_precision_kv_without_touching_padding[torch.float8_e4m3fn]` now passes on A100 (previously crashed with `type fp8e4nv not supported in this architecture`).
  - `_fp32_to_e4m3_sw` and `attention_prologue` match PyTorch `float32 → float8_e4m3fn` **bit-for-bit** (`torch.equal` on `uint8` views); attention outputs match a reference that first dequantizes the same FP8 KV values to BF16 **numerically exactly** (`atol=0, rtol=0`; this verifies exact decode math, not equivalence to BF16-cache model outputs).
- **Documents verified A100 80 GB serving (BF16 & FP8 KV) in `Inkling-2-Mini.yaml`:**
  - Adds a schema-validated (`recipes.vllm.ai/recipe.schema.json`) **NVIDIA A100 80 GB (SM80, TP1)** subsection covering extensible KV (`--gpu-memory-utilization` unset), default `--max-num-batched-tokens` (`2048` per #69715), opt-in `--kv-cache-dtype fp8` (with DSpark draft KV remaining BF16), and verified BF16/FP8 startup capacities and throughput.
- **Sampled offline non-SM80 PTX check:** All **24/24 sampled, metadata-stripped** offline PTX compilations across `sm_90`, `sm_100`, and `sm_120` matched identically on both `_rel_attention_kernel` and `_attn_prologue_kernel` (non-SM80 hardware was not live-tested).
- **Serving, kernel & accuracy tradeoffs disclosed upfront:**
  - **Primary value is KV capacity (+44–58%), not serving speed:** In synthetic 4K-prompt serving (`c=16/32`), output throughput is **−0.42% to −1.39%** without DSpark and **−2.39%** with DSpark (with DSpark draft acceptance preserved at `2.995` vs BF16 `2.967`; both sides logged Triton JIT warnings tracked in #69976). Isolated single-launch Nsight Compute (`--clock-control none`) is **1.20×–1.26×** faster on batched full-attention decode/verify (`c=16/32`) and slower on low-occupancy `c=1@64K` (`0.87×`) and windowed local decode (`0.94×`).
  - **Quantization accuracy:** WikiText-2 test PPL (7,253 tokens) `12.7285 → 12.6985 (−0.236%)`, 242-token teacher-forced PPL `11.0235 → 11.0297 (+0.056%, max abs lp diff 1.3433)`, GSM8K 5-shot strict-match `0.824 → 0.824`, `2/2` NIAH passed (`21.8K` / `43.7K`), `0/4` exact full-string greedy matches vs BF16 (expected 3-bit E4M3 mantissa rounding on open-ended generation).
  - **Scope limits:** Exact SM80 only (tested on A100 80 GB; SM86/87/89 excluded — rationale below); single-GPU TP1 live-tested (`TP>1` untested, though kernel dispatch checks `device_id=key_cache.device.index or 0`); opt-in only (`--kv-cache-dtype auto` BF16 path is completely unaffected).

## Validation

### CI Coverage & Test Summary

Upstream Buildkite CI (`.buildkite/test_areas/models_basic.yaml`) runs `tests/models/inkling2/` on **B200 (SM100)** (`inkling-unit-tests-b200`) and a filtered subset (`test_core_ops.py`/`test_moe.py`/`test_model.py`, not `test_attention.py`) on optional **DGX Spark (SM12x)** (`inkling2-sm12-tests`), with **no A100 (SM80) CI lane**. SM80 hardware validation was performed on two independent **NVIDIA A100 80 GB PCIe** hosts (CUDA 13.0, PyTorch 2.14.0+cu130, Triton 3.8.0, `vllm/vllm-openai:nightly`; published commit `2ec8037476` rebased onto `87d2ad0e7e`, tree `186e4d7f09985f778e3080ab713b5f0520110c90`; additionally, the monkeypatched SM80 unit tests run on B200 CI as well).

- **Lint, formatting & recipe schema validation:** `ruff format --check` (`6 files already formatted`), `ruff check` (`All checks passed!`), and `jsonschema.validate` on `recipes/models/thinkingmachines/Inkling-2-Mini.yaml` against `https://recipes.vllm.ai/recipe.schema.json` (**PASSED**; `hardware:` enum left unchanged since `a100` is not yet defined in the upstream schema).
- **Base-fail → PR-pass proof (`test_attention_prologue_stores_low_precision_kv_without_touching_padding`):**
  ```text
  # main (3a0b7f12c):
  $ pytest -v tests/models/inkling2/test_core_ops.py -k low_precision_kv
  FAILED tests/models/inkling2/test_core_ops.py::test_attention_prologue_stores_low_precision_kv_without_touching_padding[cache_dtype1]
  ================== 1 failed, 1 passed, 69 deselected in 1.90s ==================

  # This PR (tree 1a40cb0102c5aa7f380611519e05b670de5e4adc):
  $ pytest -v tests/models/inkling2/test_core_ops.py -k low_precision_kv
  ======================= 2 passed, 71 deselected in 1.83s =======================
  ```
- **Inkling 2 attention & core-ops test files** (`test_core_ops.py` and `test_attention.py`, covering bit-exact `_fp32_to_e4m3_sw` including `+nan→0x7F`/`-nan→0xFF` & FP32 subnormals, bit-exact `float32`-reference `attention_prologue`, both-lane `shift=0,1` `_load_fp8_kv_sm80` over all 256 bytes in BF16/FP16, `MODE_GATED` & `DRAFT=True`, CUDA graph replay with mutated Q/K/V, `seqlen`, and reversed `block_table`, numerically exact `G=128` `out`/`lse`, and allowlist + real `SpeculativeConfig`/`VllmConfig` DSpark draft guard):
  ```text
  $ pytest -v tests/models/inkling2/test_core_ops.py tests/models/inkling2/test_attention.py
  # A100 host A (latest commit 2ec8037476):
  ====================== 101 passed, 129 skipped in 48.96s =======================
  # A100 host B (verified on pre-rebase equivalent kernel tree 6b7a1af49):
  ================ 101 passed, 129 skipped, 12 warnings in 33.62s ================
  ```
  *(The 129 skipped tests are SM89+/SM90+/SM100+ native FP8/FA4/Blackwell tests.)*

### Matched Extensible KV Cache Capacity (Real Weights, `--gpu-memory-utilization` Unset, 0 `gpu_memory_utilization` Warnings)

| Matched Configuration | BF16 KV (`auto`) | SM80 FP8 KV (`fp8`, DSpark draft BF16) | Capacity Gain |
|---|---:|---:|---:|
| `262K`, `max_num_seqs=32`, DSpark (`54.69` vs `54.51 GiB` KV) | 1,069,021 tokens (4.08× @ 262K) | **1,691,075 tokens (6.45× @ 262K)** | **+58.2% (1.58×)** |
| `262K`, `max_num_seqs=32`, DSpark, `--max-num-batched-tokens 8192` | 538,528 tokens (2.05× @ 262K) | *(default `2048` kept in recipe — see #69715)* | — |
| `131K`, `max_num_seqs=64`, DSpark | 798,521 tokens (6.09× @ 131K) | **1,192,060 tokens (9.09× @ 131K)** | **+49.3% (1.49×)** |
| `131K`, `max_num_seqs=64`, No DSpark | 950,034 tokens (7.25× @ 131K) | **1,371,841 tokens (10.47× @ 131K)** | **+44.4% (1.44×)** |

*(Capacity gain is 1.44×–1.58× rather than 2.0× because conv-state caches and DSpark draft KV caches remain BF16. Under the published 262K BF16 command on 12 short explanatory prompts with 256-token outputs, measured baseline throughput is **139.75 output tok/s** at `c=1` [`n=8`, `--seed 1`, TTFT p50 `56.05 ms`, TPOT p50 `7.26 ms`] and **380.79 output tok/s** at `c=4` [`n=12`, `--seed 2`, TTFT p50 `100.41 ms`, TPOT p50 `9.61 ms`].)*

### End-to-End Serving & Accuracy Summary (Real Weights, 2× BF16 / 2× FP8 Interleaved, Extensible KV)

Measured on synthetic repetitive-sentence 4K-token prompts (`serve_4k.jsonl`, avg 3,811 input tokens, 128 output tokens) after 4-prompt warmup (both dtypes log #69976 JIT warnings during serving):

| Mode & Workload | Metric | BF16 (2 arms) | SM80 FP8 (2 arms) | Mean Delta |
|---|---|---:|---:|---:|
| **No-DSpark `c=32`** (`n=64`) | ITL p50 / Output tok/s | `26.13, 26.15 ms` / `425.31, 423.42` | **`24.97, 24.98 ms`** / `423.20, 421.97` | **−4.44%** / −0.42% |
| **No-DSpark `c=16`** (`n=32`) | TPOT p50 / Output tok/s | `53.36, 53.86 ms` / `241.56, 240.73` | `53.78, 54.43 ms` / `238.15, 237.42` | +0.93% / −1.39% |
| **DSpark `c=16`** (`n=32`, BF16 draft KV) | TPOT p50 / p99 / Output tok/s | `41.72, 42.09` / `59.08, 59.70` / `268.15, 265.17` | `42.93, 42.05` / `61.04, 66.94` / `261.73, 258.84` | +1.40% / +7.75% / −2.39% |

- **DSpark draft acceptance (`serve_4k.jsonl`, `c=16`):** FP8 `28.21%–28.79%` (`mean_acc_len = 2.975 / 3.015`) vs BF16 `27.13%–29.07%` (`3.035 / 2.899`).
- **End-to-end live verification on final commit `2ec8037476` (real `Inkling-2-Mini` weights, `--gpu-memory-utilization` unset, DSpark enabled):**
  - **CLI guard verification:** `vllm serve ... --kv-cache-dtype fp8 --speculative-config '{"method":"dspark","num_speculative_tokens":7,"kv_cache_dtype":"fp8"}'` fails cleanly at startup with `Value error, Inkling2 DSpark on SM80/SM12 requires BF16 draft KV`.
  - **Live 262K DSpark + FP8 serving (`--max-model-len 262144 --max-num-seqs 32`):** booted cleanly (`54.51 GiB`, **1,691,075 KV tokens / 6.45× @ 262K**); 242-token teacher-forced PPL `11.0235 → 11.0297` (`+0.056%`, mean abs lp diff `0.0665`, max `1.3433`); `0/4` greedy exact string matches; `2/2` NIAH passed (`21,850` & `43,662` tokens); cold/warm prefix cache exact match (`391`, `+640` hit tokens); image input & tool calling (`inkling`) passed; DSpark `mean_acceptance_length = 2.787` (`302` accepted / `169` drafts).
- **Broader accuracy evaluations (measured on an earlier build with identical SM80 encode/decode math and `--gpu-memory-utilization 0.90`):**
  - **WikiText-2 test PPL** (`wikitext-2-raw-v1`, 48 docs, 7,253 paired tokens): `12.7285` (BF16) → **`12.6985` (−0.236%)**, mean abs lp diff `0.0548`.
  - **GSM8K 5-shot** (`lm_eval --tasks gsm8k --num_fewshot 5 --limit 250`): strict-match `0.824 ± 0.024` vs `0.824 ± 0.024`; flexible-extract `0.800 ± 0.025` vs `0.776 ± 0.026`.

<details>
<summary>Reproducible commands, verbatim main-fail log, NCU table & probe script, 24/24 PTX hashes, and SM80/86/87 assembly audit</summary>

#### Verbatim `main` Failure vs PR Pass (`-k low_precision_kv`)

```text
# On main (3a0b7f12c):
E       triton.compiler.errors.CompilationError: at 1:0:
E       def _attn_prologue_kernel(
E       ^
E       ValueError("type fp8e4nv not supported in this architecture. The supported fp8 dtypes are ('fp8e4b15', 'fp8e5')")
FAILED tests/models/inkling2/test_core_ops.py::test_attention_prologue_stores_low_precision_kv_without_touching_padding[cache_dtype1]
================== 1 failed, 1 passed, 69 deselected in 1.90s ==================

# On this PR (tree 1a40cb0102c5aa7f380611519e05b670de5e4adc):
tests/models/inkling2/test_core_ops.py::test_attention_prologue_stores_low_precision_kv_without_touching_padding[cache_dtype0] PASSED [ 50%]
tests/models/inkling2/test_core_ops.py::test_attention_prologue_stores_low_precision_kv_without_touching_padding[cache_dtype1] PASSED [100%]
======================= 2 passed, 71 deselected in 1.83s =======================
```

#### Recipe Schema Validation, Capacity & Serving Commands

```bash
# Recipe schema validation (recipes/models/thinkingmachines/Inkling-2-Mini.yaml):
python3 - << 'PY'
import datetime, json, urllib.request, yaml, jsonschema
def norm(x):
    if isinstance(x, datetime.date): return x.isoformat()
    if isinstance(x, dict): return {k: norm(v) for k, v in x.items()}
    if isinstance(x, list): return [norm(v) for v in x]
    return x
schema = json.loads(urllib.request.urlopen("https://recipes.vllm.ai/recipe.schema.json").read())
doc = norm(yaml.safe_load(open("recipes/models/thinkingmachines/Inkling-2-Mini.yaml")))
jsonschema.validate(instance=doc, schema=schema)
print("JSONSCHEMA VALIDATION PASSED")
PY

# 262K DSpark capacity check (compare --kv-cache-dtype auto vs fp8):
vllm serve thinkingmachines/Inkling-2-Mini --served-model-name inkling-2-mini --port 8018 \
  --kv-cache-dtype fp8 --max-model-len 262144 --max-num-seqs 32 \
  --reasoning-parser inkling --enable-auto-tool-choice --tool-call-parser inkling \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'

# Serving benchmark (c=16 DSpark or c=16/c=32 without --speculative-config):
vllm serve thinkingmachines/Inkling-2-Mini --served-model-name inkling-2-mini --port 8019 \
  --kv-cache-dtype fp8 --max-model-len 131072 --max-num-seqs 64 \
  --reasoning-parser inkling --enable-auto-tool-choice --tool-call-parser inkling \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'

vllm bench serve --backend openai-chat --endpoint /v1/chat/completions --base-url http://127.0.0.1:8019 \
  --model inkling-2-mini --tokenizer thinkingmachines/Inkling-2-Mini \
  --dataset-name custom --dataset-path serve_4k.jsonl \
  --custom-output-len 128 --max-concurrency 16 --num-prompts 32 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99
```

#### Single-Launch Nsight Compute (`ncu --clock-control none`, synthetic tensors; GPU clocks not separately logged)

| Kernel Case | Dtype | Duration (µs) | Speedup | Regs/Thr | Smem (B) | Active Warps | DRAM % SOL | SM % SOL | Local-Mem Sectors (ld/st) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `decode_c16_full` (`16×1@8K, s=5`) | BF16 | 325.5 | — | 160 | 78,848 | 12.30% | 85.85% | 15.28% | 0 / 0 |
| `decode_c16_full` (`16×1@8K, s=5`) | **SM80 FP8** | **259.1** | **1.26×** | 164 | 74,752 | 11.80% | 54.33% | 57.75% | 0 / 0 |
| `decode_c32_full` (`32×1@8K, s=2`) | BF16 | 657.6 | — | 160 | 78,848 | 12.35% | 84.75% | 14.37% | 0 / 0 |
| `decode_c32_full` (`32×1@8K, s=2`) | **SM80 FP8** | **520.4** | **1.26×** | 164 | 74,752 | 11.39% | 53.79% | 56.73% | 0 / 0 |
| `verify_c16_full` (`16×8@8K, s=5`) | BF16 | 404.3 | — | 255 | 82,944 | 12.29% | 71.99% | 20.90% | 2,834,432 / 1,345,536 |
| `verify_c16_full` (`16×8@8K, s=5`) | **SM80 FP8** | **336.7** | **1.20×** | **248** | 82,944 | 11.87% | 43.51% | 50.00% | **0 / 0** |
| `decode_c16_local` (`16×1@8K, W=1024, s=1`) | BF16 | 57.3 | — | 163 | 78,848 | 7.48% | 63.52% | 11.94% | 0 / 0 |
| `decode_c16_local` (`16×1@8K, W=1024, s=1`) | SM80 FP8 | 60.9 | 0.94× | 166 | 74,752 | 7.50% | 31.15% | 31.40% | 0 / 0 |
| `decode_c1_64k` (`1×1@64K, s=13`) | BF16 | 163.2 | — | 160 | 78,848 | 6.25% | 85.80% | 14.72% | 0 / 0 |
| `decode_c1_64k` (`1×1@64K, s=13`) | SM80 FP8 | 188.5 | 0.87× | 164 | 74,752 | 6.25% | 37.46% | 39.34% | 0 / 0 |

#### NCU Probe Script (`ncu_probe_pr2.py`)

```python
import sys, torch
from vllm.models.inkling2.nvidia.ops.attention import plan_decode_attention
from vllm.models.inkling2.nvidia.ops.attention_sm90 import MODE_GATED, MODE_PARTIAL, rel_attention

case, dt_s = sys.argv[1], sys.argv[2]
torch.manual_seed(0); device = "cuda"
H, HKV, D, E, PAGE = 24, 8, 128, 1024, 64
cfg = {
    "decode_c16_full":  (16, 1,  8192,    0, plan_decode_attention(False, 16, 1, H, HKV, 0), MODE_PARTIAL),
    "decode_c16_local": (16, 1,  8192, 1024, 1, MODE_GATED),
    "decode_c32_full":  (32, 1,  8192,    0, plan_decode_attention(False, 32, 1, H, HKV, 0), MODE_PARTIAL),
    "decode_c1_64k":    ( 1, 1, 65536,    0, plan_decode_attention(False,  1, 1, H, HKV, 0), MODE_PARTIAL),
    "verify_c16_full":  (16, 8,  8192,    0, plan_decode_attention(False, 16, 8, H, HKV, 0), MODE_PARTIAL),
}
reqs, ql, sl_v, win, splits, mode = cfg[case]
T = reqs * ql; bpr = sl_v // PAGE
q = torch.randn(T, H, D, device=device, dtype=torch.bfloat16)
kv = torch.randn(reqs * bpr + 4, 2, PAGE, HKV, D, device=device, dtype=torch.bfloat16) * 0.5
if dt_s == "fp8":
    kv = kv.to(torch.float8_e4m3fn)
rel = torch.randn(T + 128, H, E + 256, device=device, dtype=torch.bfloat16)
gate = torch.randn(T, H * D, device=device, dtype=torch.bfloat16)
sinks = torch.randn(T, H, device=device, dtype=torch.bfloat16)
bt = torch.arange(reqs * bpr, device=device, dtype=torch.int32).view(reqs, bpr)
sl = torch.full((reqs,), sl_v, device=device, dtype=torch.int32)
cu = torch.arange(reqs + 1, device=device, dtype=torch.int32) * ql
out = (
    torch.empty(T, H * D, device=device, dtype=torch.bfloat16)
    if mode == MODE_GATED
    else torch.empty(splits, T, H, D, device=device, dtype=torch.float32)
)
lse = None if mode == MODE_GATED else torch.empty(splits, T, H, device=device, dtype=torch.float32)
for _ in range(2):
    rel_attention(
        q, kv[:, 0], kv[:, 1], out, lse, rel, gate, sinks,
        block_table=bt, cache_seqlens=sl, cu_seqlens_q=cu, max_query_len=ql,
        softmax_scale=D**-0.5, window=win, num_splits=splits, mode=mode,
    )
    torch.cuda.synchronize()
```

#### Offline Cross-Arch PTX Verification (`sm_90`, `sm_100`, `sm_120`, 24/24 sampled variants, 16-hex SHA-256 prefixes)

```text
Normalization: strip lines starting with //, .file, .loc and trailing .section .debug_* blocks.
  _attn_prologue_kernel:sm100:*bf16            base=3abb7bdaeccaed01 cand=3abb7bdaeccaed01 match=True
  _attn_prologue_kernel:sm100:*fp8e4nv         base=83c6b9b28d3eceb2 cand=83c6b9b28d3eceb2 match=True
  _attn_prologue_kernel:sm120:*bf16            base=e05f0c730fc10541 cand=e05f0c730fc10541 match=True
  _attn_prologue_kernel:sm120:*fp8e4nv         base=54f50da452f9a304 cand=54f50da452f9a304 match=True
  _attn_prologue_kernel:sm90:*bf16             base=c0820d38f723844d cand=c0820d38f723844d match=True
  _attn_prologue_kernel:sm90:*fp8e4nv          base=92cf23734a2f96b8 cand=92cf23734a2f96b8 match=True
  _rel_attention_kernel:sm100:*bf16:m0         base=7174c0c8f8fe249d cand=7174c0c8f8fe249d match=True
  _rel_attention_kernel:sm100:*bf16:m1         base=293d8ca9cb8964be cand=293d8ca9cb8964be match=True
  _rel_attention_kernel:sm100:*bf16:m2         base=c7e431399bf2cec7 cand=c7e431399bf2cec7 match=True
  _rel_attention_kernel:sm100:*fp8e4nv:m0      base=896e194a5ef81d63 cand=896e194a5ef81d63 match=True
  _rel_attention_kernel:sm100:*fp8e4nv:m1      base=f855a47755f94a8b cand=f855a47755f94a8b match=True
  _rel_attention_kernel:sm100:*fp8e4nv:m2      base=fd8d71a147a7f14f cand=fd8d71a147a7f14f match=True
  _rel_attention_kernel:sm120:*bf16:m0         base=5919a2a3d871da9e cand=5919a2a3d871da9e match=True
  _rel_attention_kernel:sm120:*bf16:m1         base=890e27bce7a42f9a cand=890e27bce7a42f9a match=True
  _rel_attention_kernel:sm120:*bf16:m2         base=0c46c3a0c1e50e29 cand=0c46c3a0c1e50e29 match=True
  _rel_attention_kernel:sm120:*fp8e4nv:m0      base=d5840e835ddb7915 cand=d5840e835ddb7915 match=True
  _rel_attention_kernel:sm120:*fp8e4nv:m1      base=b3399241752fd9f6 cand=b3399241752fd9f6 match=True
  _rel_attention_kernel:sm120:*fp8e4nv:m2      base=5a13fbac16a604b7 cand=5a13fbac16a604b7 match=True
  _rel_attention_kernel:sm90:*bf16:m0          base=e2d0de9a4710c49b cand=e2d0de9a4710c49b match=True
  _rel_attention_kernel:sm90:*bf16:m1          base=c4dfee8084bd1184 cand=c4dfee8084bd1184 match=True
  _rel_attention_kernel:sm90:*bf16:m2          base=616658e5c7cb5195 cand=616658e5c7cb5195 match=True
  _rel_attention_kernel:sm90:*fp8e4nv:m0       base=e1bd3bf2f4ea36de cand=e1bd3bf2f4ea36de match=True
  _rel_attention_kernel:sm90:*fp8e4nv:m1       base=0750537abd897f77 cand=0750537abd897f77 match=True
  _rel_attention_kernel:sm90:*fp8e4nv:m2       base=2905107067ec1f8a cand=2905107067ec1f8a match=True
```

#### Offline `sm_80` vs `sm_86` vs `sm_87` Assembly Audit (`triton.compile` + `ptxas -v` + `cuobjdump --dump-sass`, exact runtime `num_warps`/`num_stages`, unaligned offline ASTSource)

*(Note: offline `ASTSource` compiles without runtime 16-byte stride alignment attributes, so `cp.async` buffering stays smaller (`40,960–49,152 B` smem) than live aligned Triton JIT launches (`74,752–82,944 B` smem, `164–248` regs, `0/0` spills in NCU above). On `sm_86`/`sm_87`, both PTX and SASS differ from `sm_80`, extra spills appear where `sm_80` has `0/0`, and live `74.7–82.9 KB` smem drops from 2 CTAs/SM on A100's 164 KB smem to 1 CTA/SM on SM86/87's 100 KB smem.)*

```text
ptxas: Build cuda_13.2.r13.2/compiler.37953736_0
Kernel (exact runtime stages/warps) | Arch | PTX SHA          | SASS SHA         | Smem B | Regs |    Spills | SASS#
--------------------------------------------------------------------------------------------------------------------
rel_m2_bm16_bn128_w0_s2            | sm80 | 741ba8ef575c054c | d824501100ac1f69 |  40960 |  255 |       0/0 |  9248
rel_m2_bm16_bn128_w0_s2            | sm86 | c09127eb377639d9 | bef2f27e8eb5415e |  40960 |  227 |       0/0 |  9744
rel_m2_bm16_bn128_w0_s2            | sm87 | 4fcc551bd72a1ce9 | 3a8974cfa3c80bae |  40960 |  227 |       0/0 |  9776
rel_m1_bm16_bn128_w1024_s2         | sm80 | 3465b37f7fe2c632 | d00b927e1f609943 |  40960 |  255 |       0/0 | 10240
rel_m1_bm16_bn128_w1024_s2         | sm86 | 852de0ebfbc7a55a | 1b7a33b918daf71b |  40960 |  255 |     40/40 | 10560
rel_m1_bm16_bn128_w1024_s2         | sm87 | 02d1dfc956317b95 | 3ea48970756b3446 |  40960 |  255 |     40/40 | 10592
rel_m2_bm32_bn128_w0_s2            | sm80 | 4c15ae08d39f729c | 0d1dd7ad72dc2046 |  49152 |  255 |   548/424 | 14512
rel_m2_bm32_bn128_w0_s2            | sm86 | e54b55ca59e4abe6 | 85b44bfa086e7386 |  49152 |  255 |   572/428 | 14720
rel_m2_bm32_bn128_w0_s2            | sm87 | 056c91c73824b772 | e157e832d14e7a5b |  49152 |  255 |   572/428 | 14768
rel_m0_bm64_bn64_w0_s1             | sm80 | 4b07c8374b145e73 | 438a1f796b24cc71 |  40960 |  255 | 1964/1632 | 17488
rel_m0_bm64_bn64_w0_s1             | sm86 | 138aba193e69d12f | 5fe16c9bcdae2bd2 |  40960 |  255 | 1564/1256 | 17024
rel_m0_bm64_bn64_w0_s1             | sm87 | c9516033b02a0391 | e52a64b5897c099e |  40960 |  255 | 1564/1256 | 17072
rel_m0_bm64_bn64_w1024_s1          | sm80 | 351384196cfff7d3 | 2cc47409483ce6c2 |  40960 |  255 | 1956/1624 | 17744
rel_m0_bm64_bn64_w1024_s1          | sm86 | 5e627aad564dc0af | ca7b105aebb02680 |  40960 |  255 | 1564/1256 | 17024
rel_m0_bm64_bn64_w1024_s1          | sm87 | 0a52feedf40031fe | 6709b7fd2c66c975 |  40960 |  255 | 1564/1256 | 17072
attn_prologue_dyn0                 | sm80 | 066f0e55c8e74393 | e2d52232860e1c4f |  18944 |  120 |       0/0 |  9568
attn_prologue_dyn0                 | sm86 | ebc1cb174d9726bc | 89dafbc181aa6ba8 |  18944 |  126 |       0/0 |  9552
attn_prologue_dyn0                 | sm87 | 34c70c27e18e4e9d | a103622ee0c46d3d |  18944 |  126 |       0/0 |  9584
attn_prologue_dyn1                 | sm80 | 80fa82e6a46d12e9 | a1a59f54190b57c4 |  18944 |  112 |       0/0 |  9984
attn_prologue_dyn1                 | sm86 | 8a75562dcfd556e3 | 982f9de78a5dd972 |  18944 |  128 |       4/4 |  9840
attn_prologue_dyn1                 | sm87 | e60157fa2337ce39 | 989b727158e44d77 |  18944 |  128 |       4/4 |  9872
OVERALL: ALL_PTX_IDENTICAL=False | ALL_SASS_IDENTICAL=False
```

</details>

## Details

### Why This Does Not Duplicate an Existing PR

Checked all 100 open `vllm-project/vllm` PRs matching `"inkling"` plus targeted queries for `"attention_sm90"`, `"Inkling-2-Mini"`, and `"sm80"` / `"ampere"`:
- **#69486** enables FP8 KV cache on **Hopper (SM90)** using native SM89+ instructions (`fp8e4nv` / `cvt.rn.f16x2.e4m3x2`), which do not exist on Ampere SM80.
- **#55173** proposes general Triton FP8 conversion helpers, which is still unmerged; keeping both the ~20-line FTZ-safe single-rounded encoder (`_fp32_to_e4m3_sw`) and `2^-8` scale-folded PTX decoder self-contained inside `vllm/models/inkling2/nvidia/ops/` avoids a cross-PR dependency and can adopt a shared encoder helper later if #55173 lands.
- **#70269** (SM8x low-M linear/router kernels), **#70530** (SM8x/SM90 loop controller fusion), and **#70529** (batch invariance) touch orthogonal components and do not enable SM80 FP8 KV.
No open PR enables Inkling 2 FP8 KV cache on SM80 or fixes the failing A100 `test_core_ops.py` FP8 prologue test.

### Design Decisions & Rationale

1. **FTZ-safe single-rounded FP32 → E4M3FN encoder (`vllm/models/inkling2/nvidia/ops/sconv.py`):**
   - Standard float-rescaling FP32→E4M3 tricks (multiplying by `2^-120` to reuse FP32 subnormal rounding) flush E4M3 subnormals to zero under CUDA/Triton's default FTZ mode. `_fp32_to_e4m3_sw` operates purely in `uint32` arithmetic: normals clamp at `448.0` (`0x43E00000`), bias-adjust `-(120 << 23)`, and round-to-nearest-even (`+ 0x7FFFF + ((clamped >> 20) & 1)`); subnormals shift the implicit-1 significand `sig24` by `shift = min(141 - exp, 25)` (guaranteed in `[6, 25]`) with exact tie-to-even carrying cleanly across `0x07 → 0x08`; NaNs preserve sign (`0x7F`/`0xFF`).
   - Encoding directly from FP32 `y` in `_kv_conv_tile` is **single-rounded**, avoiding FP32→BF16→E4M3 double rounding (#69199).
2. **Packed `uint16` `2^-8` scale-folded PTX decode + 3-op SIMD NaN fixup (`vllm/models/inkling2/nvidia/ops/attention_sm90.py`):**
   - E4M3FN exponent bias (`7`, subnormal `2^-6`) and FP16 bias (`15`, subnormal `2^-14`) differ by exactly `8` in both normal and subnormal regimes. Unpacking two E4M3 bytes from `uint16` via `prmt.b32` + bit-shifts yields two FP16 values at exact scale `2^-8`.
   - E4M3 NaN (`0x7F`/`0xFF`) shifts to magnitude `0x3F80`. Adding `0x00800080` sets bit 14/30 *only* for `0x3F80` without carrying out of bit 15 (`0x3F80 + 0x0080 = 0x4000`); masking `& 0x40004000` and ORing into `f16x2` produces IEEE-754 FP16 quiet NaN (`0x7F80`/`0xFF80`, preserving sign) in **3 predicate-free integer SIMD ops (`add.u32`, `and.b32`, `or.b32`)**.
   - For `bfloat16`, the PTX block fuses `cvt.f32.f16` (non-FTZ, converting `2^-17` FP16 subnormals losslessly into normal FP32) and `cvt.rn.bf16x2.f32 bf16x2, f1, f0` (reversed operand order places `f0` in low 16 bits, avoiding slower post-interleave FP16→BF16 casts). For `float16`, SM80 FP16 MMA preserves subnormals without flushing.
   - Multiplying once by exact power-of-two `256.0` (`2^8`) in `qk_scale` (for `K`) and once in the output epilogue (for `V`) performs an exponent-only shift with zero mantissa rounding (`atol=0, rtol=0` numerically exact vs dequantized FP8); LSE needs no rescaling because `qk_scale` already restores exact logits.
3. **Host `.view(torch.uint8)` + `!= torch.uint8` guards & `SW_FP8`/`STORE_FP8_SW` isolation:**
   - Triton on SM80 rejects `*fp8e4nv` kernel pointer signatures, so host wrappers reinterpret `float8_e4m3fn` caches via `.view(torch.uint8)` strictly under explicit `SW_FP8` / `STORE_FP8_SW` (`tl.constexpr = False` by default), with all 24 sampled Hopper/Blackwell/SM120 PTX variants matching identically.
   - Both `attention_prologue` and `rel_attention` assert `key_cache.dtype != torch.uint8` so callers passing raw `uint8` cannot bypass software FP8 into illegal SM89 PTX or silent float-to-int truncation.
4. **Why exact SM80 only (excluding SM86/SM87/SM89), why DSpark draft KV stays BF16, and why `"float16"` is omitted:**
   - **SM86/SM87:** Offline `ptxas`/`cuobjdump` shows non-identical PTX/SASS and extra spills on SM86/87; additionally, SM86/87's 100 KB per-SM smem limit (vs A100's 164 KB) is expected to cap runtime `74.7–82.9 KB` kernels at 1 CTA/SM (an architectural estimate, as SM86/87 hardware was not available for live testing).
   - **SM89:** Has native `cvt.rn.f16x2.e4m3x2` hardware PTX; excluded from the allowlist due to unverified Triton FP32→FP8 double-rounding (#69199) and no SM89 test hardware.
   - **DSpark draft KV (`vllm/models/inkling2/speculator_config.py`):** Enforces BF16 draft KV (`"auto"`, rejecting explicit `"fp8"`) on SM80/SM12x in both `adapt_draft_model_config` and `apply_options` (so explicit `method="dspark"` triggers the guard via `SpeculativeConfig.__post_init__`), because DSpark draft K/V are unnormalized (unlike target K/V clipped/RMS-normed in `attention_prologue`) and written through generic `do_kv_cache_update` rather than `sconv.py`.
   - **`"float16"` omitted from `supported_kv_cache_dtypes` on SM80:** Offers no VRAM savings over BF16 and disables speculative decoding.
5. **Prefill `BLOCK_M=64, num_stages=1` cap (guarded by `group <= 64`):**
   - On SM80 software FP8 prefill, `BM=128, warps=8, stages=2` suffers **`11,360 / 11,740 B` compiler spills** (`regs=32`, `65.5 KB` smem); capping `BLOCK_M=64, warps=4, stages=1` reduces spill stores by **82.7%** and spill loads by **86.1%** (`1,964 / 1,632 B`, `40.9 KB` smem). Guarding with `group <= 64` and `assert block_m >= group` prevents `tokens_per_tile == 0` for large GQA groups (`G=128`).
6. **Documentation & diff size:**
   - Diff size: `+178/−12` production Python lines across 4 files (`attention.py`, `speculator_config.py`, `ops/sconv.py`, `ops/attention_sm90.py`), `+590/−3` test lines across 2 files (`test_core_ops.py`, `test_attention.py`), and `+44/−9` docs lines in `recipes/models/thinkingmachines/Inkling-2-Mini.yaml`.
   - `Inkling-2-Mini.yaml` is updated in this same PR (per `AGENTS.md` user-visible feature docs policy) to document verified A100 80 GB deployment with both BF16 default and opt-in `--kv-cache-dtype fp8`, leaving `--gpu-memory-utilization` unset (default extensible KV) and `--max-num-batched-tokens` at default `2048` (#69715), without altering the `hardware:` schema enum (`recipe.schema.json` validated).

### AI Assistance & Provenance Disclosure

AI assistance (GitHub Copilot) was used for implementation, profiling analysis, test authoring, recipe documentation, and multi-pass review. All SM80 unit tests (101 passed; 129 SM89+/non-SM80 skipped), NCU profiles, capacity checks, serving runs, correctness evaluations, and recipe schema checks were executed directly on NVIDIA A100 80 GB hardware; cross-architecture `sm_90`/`sm_100`/`sm_120` PTX and `sm_86`/`sm_87` PTX/SASS audits were compiled/disassembled offline via Triton/`ptxas`/`cuobjdump`. *(Runtime logs print wheel stamp `g70b67cf80` from the nightly wheel's static `_version.py`; published commit `2ec8037476` / tree `186e4d7f09985f778e3080ab713b5f0520110c90` is rebased onto `87d2ad0e7e` with identical kernel code to the profiled A100 builds.)*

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
