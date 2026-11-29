# Campaign Plan: Inkling 2 Mini on NVIDIA A100 80 GB (SM80)

## Objective
Produce multiple independent, upstream-quality PR branches (each in its own clean git worktree off `upstream/main`, pushed only to the personal fork, never opened upstream without human review) that meaningfully improve **Thinking Machines Lab Inkling 2 Mini** performance and robustness on **A100 (SM80, TP=1)**.

## Topology & Node Split
- **Node 0 (`inkling-dev-0`, 1× A100 80 GB PCIe):** Sequential discovery, kernel engineering, CUPTI microbenchmarks, unit tests, keep/revert loop.
- **Node 1 (`inkling-eval-1`, 1× A100 80 GB PCIe):** Parallel discovery, then independent zero-trust E2E verification (interleaved `base / cand / cand / base` serving on the same GPU, `vllm bench forward` kernel diffs, full accuracy & edge-case suite).

## Workload Matrix (Real Weights, TP=1)
- **Step-level (`vllm bench forward --load-format auto --profile-dir`):**
  - Decode: `1*1@8192`, `4*1@8192`, `16*1@8192`, `1*1@65536`
  - DSpark verify (`k=7`): `1*8@8192:7`, `4*8@8192:7`, `16*8@8192:7`
  - Prefill: `1024`, `4096`, `16384`
  - Prefix-hit / chunked prefill: `512@65536`
- **Serving (`vllm bench serve --backend openai-chat --endpoint /v1/chat/completions`):**
  - Realistic chat prompts (GSM8K + coding / SPEED-Bench — never random tokens for DSpark), `C=1, 4, 16, 64`, DSpark off & on, interleaved `base / cand / cand / base` on Node 1.

## Target Execution Waves (Re-ranked by Live Profiling in Phase 1)
1. **Wave 1 — Kernel Performance PRs (Sequential Worktrees):**
   - Candidate pool (excluding claimed upstream PRs like `#70269`, `#70466` SM120, `#69711` SM90, `#69486` SM90, `#70154`, `#69444`, `#70034`, `#69976`):
     1. Fused `short_conv` + `attn_res` (+ `RMSNorm`) for non-SM90/SM100 (`ops/conv_mix.py`, `ops/attn_res.py`).
     2. Triton relative attention (`ops/attention_sm90.py`, `attention.py`): SM80 tile/stage tuning, skipping masked `rel_logits` on `n < n_bias`, scalar page loads when `PAGE >= BLOCK_N`, split-KV prefill.
     3. Lossless BF16 DSpark Markov-head fusion (`dspark.py`, `speculator.py`, `ops/dspark.py`).
     4. SM80 FP8 (E4M3) KV cache (software encode + branchless bit-shift FP16 decode).
     5. SM80 prefill loop controller fusion (`loop.py`, `ops/loop.py`).
     6. SM80 Humming MoE host/alignment overhead & TP=1 `combine + mlp_sconv` fusion (`ops/moe_sm90.py`).
2. **Wave 2 — Correctness:** Investigate unclaimed DSpark greedy divergence (`vllm-project/vllm#70267`) once Wave 1 DSpark work settles.
3. **Wave 3 — Recipe:** Add verified A100-80GB serving entry to `recipes/models/thinkingmachines/Inkling-2-Mini.yaml`.

## Hard Promotion Gates
- `<= 250` production LOC (up to ~350 only with strong justification + E2E gain); zero new CLI flags/env vars.
- `>= 15%` isolated kernel speedup OR `>= 1.5–2%` E2E serving improvement (`>= 3x` base-vs-base noise spread), zero regressions across regimes.
- Zero regressions on `pytest tests/models/inkling2`, `VLLM_GPU_SYNC_CHECK=error`, `--jit-monitor-mode error`, offline SM90/SM100/SM120 PTX non-regression, GSM8K, Wikitext-2 PPL, NIAH, prefix caching, DSpark acceptance length, multimodal/tool/reasoning smoke, and `pre-commit`.
- Explicit **APPROVE** from Strict Maintainer Reviewer persona before pushing to personal fork.
