<!-- markdownlint-disable -->

## Overview

**Part 3 of 3 — Inkling 2 on NVIDIA A100 (SM80) series** (all parts are independent and reviewable standalone; related to vllm-project/vllm#69156):
- **Part 1 (#3):** Enable opt-in FP8 (E4M3) KV cache on SM80 (+44–58% extensible KV capacity; fixes failing A100 FP8 prologue test on `main`).
- **Part 2 (#2):** Isolate & optimize SM80 BF16/FP16 Triton relative-bias attention (`ops/attention_sm80.py`) and split-KV prefill (`1.92×` `128@64K` cached-prefix forward; eliminates 4.18M local-memory sectors on DSpark verify).
- **Part 3 (this PR, #1):** Verified NVIDIA A100 80 GB deployment guide in `recipes/models/thinkingmachines/Inkling-2-Mini.yaml`.

Add a verified single-GPU **NVIDIA A100 80 GB (SM80, TP1)** deployment subsection to `recipes/models/thinkingmachines/Inkling-2-Mini.yaml`, tested on stock `main` (`3a0b7f12c`) using vLLM 0.34+'s default extensible KV cache (`--gpu-memory-utilization` left unset).

Related upstream PRs/issues: advances vllm-project/vllm#69156 (Ampere support); complementary to vllm-project/vllm#70099 (Hopper recipe) and vllm-project/vllm#69169 (Jetson AGX Thor recipe); references vllm-project/vllm#69715 (conv-state admission padding when raising `--max-num-batched-tokens`). Standalone on stock `main` with zero dependency on other open PRs.

## Claims

- Adds a tested A100 80 GB serving configuration (`262K` context, `max_num_seqs=32`, BF16 KV cache, DSpark speculative decoding, reasoning, and tool calling) to `Inkling-2-Mini.yaml`, updates `date_updated: 2026-11-28`, and adds A100 80 GB to the verified hardware list.
- Passes schema validation against `https://recipes.vllm.ai/recipe.schema.json` without changing the `hardware:` enum (which does not currently define an `a100` key).
- On stock `main` (`3a0b7f12c`, dedicated A100 80 GB PCIe), startup commits **54.69 GiB** to the extensible KV cache with **0** `gpu_memory_utilization` warnings and reports **1,069,021 KV-cache tokens** (**4.08×** estimated max concurrency at 262K context).
- On short explanatory CS/systems prompts (256-token outputs, sampled from the 12-prompt `short_prompts.jsonl` below) under the published 262K command, measured throughput is **139.8 output tok/s** at `c=1` (`n=8`, `7.26 ms` median TPOT) and **380.8 output tok/s** at `c=4` (`n=12`, `9.61 ms` median TPOT).

## Validation

- **CI coverage & runtime provenance note:** Automated CI does not run live A100 80 GB serving for recipe files; schema validation and live serving were executed manually on an NVIDIA A100 80 GB PCIe host (CUDA 13.0, PyTorch 2.14.0+cu130, `vllm/vllm-openai:nightly` wheel overlay with Python checkout at `3a0b7f12c` — server logs print wheel stamp `g70b67cf80` from the nightly wheel's static `_version.py`). No code or unit-test files are modified (`+32/−6` lines in `Inkling-2-Mini.yaml`).
- **Recipe schema validation:** **PASSED** against `https://recipes.vllm.ai/recipe.schema.json`.
- **Live startup & smoke check (`--gpu-memory-utilization` unset, 0 `gpu_memory_utilization` warnings):**
  - Startup reported `54.69 GiB` committed (`24,888` blocks), `GPU KV cache size: 1,069,021 tokens`, `Maximum concurrency for 262,144 tokens per request: 4.08x`. (Standard Inkling 2 startup warnings for `max_num_scheduled_tokens`, `encoder_cache_size`, and DSpark multimodal draft input still appear.)
  - Chat-completion smoke test (`"What is 17*23?"`) returned `"391"` with Inkling reasoning trace. *(Note: `--enable-auto-tool-choice --tool-call-parser inkling` was loaded cleanly by the server, though this smoke check did not execute a live tool-call round-trip.)*
- **Measured startup KV capacity across tested A100 80 GB configurations (all with `--gpu-memory-utilization` unset, `--max-num-batched-tokens` default `2048` except where noted):**

| Configuration | Committed KV Cache | Reported KV Cache Size | Estimated Max Concurrency @ `max_model_len` |
|---|---:|---:|---:|
| `262144`, `max_num_seqs=32`, DSpark (published command) | 54.69 GiB | **1,069,021 tokens** | **4.08×** (@ 262K) |
| `262144`, `max_num_seqs=32`, DSpark, `--max-num-batched-tokens 8192` | 52.68 GiB | 538,528 tokens | 2.05× (@ 262K) |
| `131072`, `max_num_seqs=64`, No DSpark | 56.64 GiB | **950,034 tokens** | **7.25×** (@ 131K) |
| `131072`, `max_num_seqs=64`, DSpark | 54.28 GiB | **798,521 tokens** | **6.09×** (@ 131K) |

- **Measured throughput on the published 262K command (256-token outputs, verbatim `short_prompts.jsonl` below):**
  - `c=1` (`n=8`, `--seed 1`, 229 input / 2,048 output tokens): **139.75 output tok/s**, TTFT p50 `56.05 ms`, TPOT p50 `7.26 ms`, ITL p50 `14.90 ms`, E2EL p50 `1,907.22 ms`.
  - `c=4` (`n=12`, `--seed 2`, 332 input / 3,072 output tokens): **380.79 output tok/s**, TTFT p50 `100.41 ms`, TPOT p50 `9.61 ms`, ITL p50 `21.48 ms`, E2EL p50 `2,564.11 ms`.

<details>
<summary>Reproducible commands (schema check, serve, c=1 & c=4 bench) and verbatim <code>short_prompts.jsonl</code></summary>

#### 1. Recipe Schema Validation

```bash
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
```

#### 2. Published Server & Benchmark Commands

```bash
# Start server on 1x A100 80 GB:
vllm serve thinkingmachines/Inkling-2-Mini \
  --max-model-len 262144 \
  --max-num-seqs 32 \
  --reasoning-parser inkling \
  --enable-auto-tool-choice \
  --tool-call-parser inkling \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'

# Single-stream (c=1, n=8, seed 1):
vllm bench serve \
  --backend openai-chat --endpoint /v1/chat/completions --base-url http://127.0.0.1:8000 \
  --model thinkingmachines/Inkling-2-Mini \
  --dataset-name custom --dataset-path short_prompts.jsonl --seed 1 \
  --custom-output-len 256 --max-concurrency 1 --num-prompts 8 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99

# Concurrent (c=4, n=12, seed 2):
vllm bench serve \
  --backend openai-chat --endpoint /v1/chat/completions --base-url http://127.0.0.1:8000 \
  --model thinkingmachines/Inkling-2-Mini \
  --dataset-name custom --dataset-path short_prompts.jsonl --seed 2 \
  --custom-output-len 256 --max-concurrency 4 --num-prompts 12 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99
```

#### 3. Verbatim `short_prompts.jsonl` (12 prompts)

```jsonl
{"prompt": "In ~150 words, explain virtual memory paging on GPUs."}
{"prompt": "In ~150 words, write a binary search in Python."}
{"prompt": "In ~150 words, explain TCP congestion control."}
{"prompt": "In ~150 words, compare B-trees and LSM-trees."}
{"prompt": "In ~150 words, describe Raft leader election."}
{"prompt": "In ~150 words, explain HTTP/3 QUIC multiplexing."}
{"prompt": "In ~150 words, write a thread-safe LRU cache in Python."}
{"prompt": "In ~150 words, explain attention KV caching."}
{"prompt": "In ~150 words, describe CUDA warp divergence."}
{"prompt": "In ~150 words, explain consistent hashing."}
{"prompt": "In ~150 words, describe lock-free ring buffers."}
{"prompt": "In ~150 words, explain memory coalescing on GPUs."}
```

</details>

## Details

### Why This Does Not Duplicate an Existing PR

Checked all 100 open `vllm-project/vllm` PRs matching `"inkling"` plus targeted queries for `"Inkling-2-Mini"`: **vllm-project/vllm#70099** covers Hopper (`H100`/`H200`) and **vllm-project/vllm#69169** covers Jetson AGX Thor; no open PR adds a verified NVIDIA A100 80 GB deployment guide to `Inkling-2-Mini.yaml`.

### Rationale Behind Each Recipe Choice

- **Leaving `--gpu-memory-utilization` unset:** Uses vLLM 0.34+'s default extensible KV cache (assuming a dedicated GPU with no competing allocations). Passing `--gpu-memory-utilization 0.90` triggers `extensible_kv_cache.py:669` warnings and reduces reported 262K DSpark KV capacity from `1,069,021` to `~947K` tokens (~6.2 GiB lost).
- **Keeping `--max-num-batched-tokens` at default (`2048`):** Raising it to `8192` drops reported KV capacity from **1,069,021 tokens (4.08×)** to **538,528 tokens (2.05×)** due to conservative conv-state admission padding (vllm-project/vllm#69715).
- **BF16 KV cache (default `auto`):** Stock `main` (`vllm/models/inkling2/nvidia/attention.py`) currently rejects FP8 KV cache on SM80; this recipe documents what works out of the box on `main`.
- **Context length, concurrency cap & DSpark settings:** `--max-model-len 262144` and `{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}` match the existing 262K H100/DGX Spark and GB200 DSpark settings in the same recipe; `--max-num-seqs 32` is chosen specifically for 80 GB VRAM headroom at 262K context (reducing CUDA graph / activation footprint so 54.69 GiB remains for KV cache).
- **Preserving `hardware:` keys & section placement:** `recipe.schema.json` does not currently include an `a100` hardware enum key, so `hardware:` is unchanged; the existing tool-calling note remains above the A100 subsection so it still applies to all configurations.

### AI Assistance Disclosure

AI assistance (GitHub Copilot) was used to draft the documentation and run schema/benchmark checks. All commands, schema checks, and live serving measurements were executed directly on NVIDIA A100 80 GB hardware.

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
