# vllm-a100-climber

A lightweight harness, guardrail framework, and campaign workbench for discovering, optimizing, and rigorously verifying **NVIDIA A100 (SM80)** performance and correctness contributions to `vllm-project/vllm`.

## Architecture

- **Upstream code stays separate:** All vLLM code changes happen in clean git worktrees off a single canonical vLLM clone (`origin` = personal fork, `upstream` push `DISABLED`). No harness files, logs, or diaries ever enter vLLM commits.
- **Dual-node role split (2× single-GPU A100 80 GB nodes, TP=1):**
  - **Node 0 (`dev`)**: Sequential bottleneck discovery, kernel edits, cold-L2 CUPTI microbenchmarks, unit tests, and keep/revert hill-climbing.
  - **Node 1 (`eval`)**: Parallel baseline discovery and independent end-to-end verification (interleaved `base / cand / cand / base` `vllm bench serve` on the same GPU, `vllm bench forward` kernel diffs, `lm_eval` GSM8K, Wikitext-2 PPL, long-context NIAH, prefix-cache checks, and offline SM90/SM100/SM120 PTX non-regression).
- **Multi-persona quality gate:** Every PR candidate passes Builder → Independent Verifier → Strict vLLM Maintainer Review before graduating to a fork branch / fork draft PR and local `PR_DESCRIPTION.md`.

## Layout

- `AGENTS.md` — Hard guardrails, vLLM 0.34+ extensible-KV & profiling traps, cross-platform test hygiene, upstream PR packaging/template rules, and 5-angle review gates.
- `deploy/` — AKS pod manifests (namespace-scoped, NVMe mount, ACR token + scope-map image pull), cleanup, and pod provisioning scripts.
- `harness/` — Discovery profiling (`discover_inkling2.sh`), Amdahl/SOL% kernel ranker (`rank_kernels.py`), boost-clock Nsight Compute A/B runner & CSV parser (`ncu_compare.py`), offline SM90/100/120 PTX + SM80/86/87 PTX/SASS assembly auditor (`check_ptx_nonregression.py`), cold-L2 CUPTI template (`cupti_bench_template.py`), full-warmed provenance-stamped interleaved serving runner (`bench_serve_interleaved.sh`), E2E correctness suite (`eval_inkling2_correctness.py`), and 30s GPU telemetry/VRAM sweeper (`gpu_monitor.sh`).
- `skills/` — SM80 Inkling 2 optimization playbook (`sm80-inkling2-playbook.md`), 5-angle strict maintainer review rubric (`strict-maintainer-review.md`), and A100/SM80 target discovery & hardware-math methodology (`upstream-pr-discovery-playbook.md`).
- `tests/` — CPU unit tests for harness and leak-checker utilities (`python3 -m unittest discover -s tests -v`).
- `campaigns/` — Per-model campaign plans, live `STATUS.md`, `DIARY.md`, `experiments.tsv`, and per-PR evidence packs.
- `tools/` — Secret/identifier leak checker (`check_leaks.py`) and git hook installer (`install_hooks.sh`).

## Shipped Upstream Results
- **Campaign `2026-11-inkling2-mini`:**
  - **Part 1 (`vllm-project/vllm#70581`):** Ampere & Ada (SM80/SM86/SM89) opt-in FP8 (E4M3FN) KV cache (`+21.7%` at `mnbt=8192` to `+44.4–58.2%` at `mnbt=2048`, up to `1.69M` tokens @ 262K; `1.30x–1.39x` A100 decode/verify NCU; fixes failing Ampere test on `main`) + concise Ampere/Ada recipe update.
  - **Part 2 (`vllm-project/vllm#70582`):** Exact-SM80 BF16/FP16 Triton relative-bias attention fast path inside `ops/attention_sm90.py` & split-KV prefill (`1.92×` `128@64K` cached-prefix forward; eliminates `4.18M` local-memory sectors on verify).

## Setup

```bash
cp .env.example .env
# Populate .env with your cluster, ACR, and node settings.
bash tools/install_hooks.sh
```
