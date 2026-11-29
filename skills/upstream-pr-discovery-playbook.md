# A100 (SM80) Target Discovery, Hardware-Math & Sub-Repo Playbook

Use this checklist before starting a profiling campaign so every engineering pass targets a genuine hardware bottleneck or correctness gap with clean, verifiable upstream scope.

## 1. Pre-Profiling Target-Discovery Loops

1. **Audit open hardware tracking issues and failing/skipped A100 unit tests first:**
   - Search open SM80/Ampere tracking issues (`gh issue list --repo vllm-project/vllm --search "SM80 OR A100 OR Ampere"`) and run targeted `pytest` suites directly on physical A100 hardware.
   - Fixing a real `main` failure on SM80 (rather than adding a `skip`) yields an immediate, reproducible `main`-fail → PR-pass validation anchor.
2. **Audit measurement and determinism invariants on live serving runs:**
   - **Cold prefix isolation (`ISOLATE_RUN_PREFIX_CACHE=1`):** Consecutive benchmark steps (`c=1, 4, 16`) and warmups against one live server must use distinct per-step `cache_salt` values; verify `vllm:prefix_cache_hits` delta is `0` on non-hot-prefix runs.
   - **Same-step sibling batching (`[prompt] * 4`):** Submit identical cold prompts in a single scheduler step and compare both against each other and against a salted solo run to catch in-place state races (e.g., short-conv or recurrent caches).
3. **Test real public checkpoints end-to-end, not only synthetic tensors:**
   - Load real model weights and verify teacher-forced perplexity, greedy outputs, GSM8K, long-context NIAH, and speculative acceptance rate alongside kernel microbenchmarks.

## 2. SM80 Hardware-Math & Kernel-First Diagnostics

1. **Sweep non-power-of-two batch sizes around A100's 108 SMs:**
   - Power-of-two sweeps (`1, 4, 8, 16, 32, 64`) hide tail-wave quantization cliffs and split-KV/split-K cutoff regressions.
   - Include **108-SM wave-boundary shapes** (`24, 28, 32, 36, 40, 48, 52, 56, 104, 112`) during discovery profiling (`vllm bench forward` + `nsys`) to expose sudden latency jumps where grids spill a few CTAs onto an almost-empty second wave.
2. **Model fixed split/reduction tax against HBM streaming time:**
   - Fit kernel duration as `T(K) = T_fixed + bytes / BW_achieved` across reduction dimension `K`.
   - When weights or KV cache stream in `< 15 us`, Stream-K or multi-split reductions can add fixed pipeline-refill and global-reduction overhead larger than the streaming time; 1-wave data-parallel tiles often outperform split-K at low `M`.
3. **Audit conservative compile-time guards and post-load masks before writing new kernels:**
   - Grep target directories for `has_device_capability`, `is_device_capability`, `is_local`, `window_size`, and post-load `tl.where` masks.
   - Moving a mask predicate directly into `tl.load(..., mask=...)` can shrink shared-memory live ranges and raise SM occupancy inside a tiny diff, and auditing capability gates catches both unnecessary SM80 exclusions and ROCm-unsafe `has_device_capability(89)` checks (`gfx942` reports `(9, 4)`).
4. **Hold reduction structure fixed for batch invariance and FP32 rounding accuracy:**
   - Keep `BLOCK_K` constant across `M` buckets per `(N, K)` shape, use fixed-width KV splits rather than batch-dependent split counts, and accumulate partial sums in FP32 in deterministic order before rounding once to BF16.
5. **Prove both cross-arch PTX identity AND same-arch untouched-regime SASS identity:**
   - Whenever modifying a shared kernel behind a constexpr or runtime flag (e.g., `WINDOW=0`, `head_dim=128`, `VLLM_BATCH_INVARIANT=0`, `FP8_SW_DECODE=False`), run `harness/check_ptx_nonregression.py`'s `compile_sass_sha256` / `compare_untouched_sass` to prove untouched SM80 specializations emit byte-identical SASS, alongside cross-arch `sm_90/100/120` PTX checks.
6. **Use rotating-buffer single-CUDA-graph timing for `5-15 us` decode kernels:**
   - Per-replay `l2_flush.zero_()` + `cudaEvent` pairs introduce launch jitter comparable to short decode kernels.
   - Use `harness/cupti_bench_template.py`'s `bench_rotating_cuda_graph` with rotating input replicas totaling `>= 256 MiB` (`> 6x` A100's 40 MB L2) inside one `torch.cuda.CUDAGraph()` and interleaved ABBA rounds.

## 3. Sub-Repo Routing & PR Queue Discipline

1. **Respect `vllm-project/vllm`'s 6-open-PR cap (`docs/contributing/README.md`):**
   - Non-committers are capped at **6 open PRs** in `vllm-project/vllm`. Keep active slots focused on the cleanest, highest-impact changes.
2. **Route fixes to the owning sub-repository:**
   - **Low-bit GEMM / W4A16 / INT4 / FP8 / NVFP4 kernels & heuristics:** `vllm-project/humming`.
   - **FlashAttention CUDA kernels & split/pack heuristics:** `vllm-project/flash-attention`.
   - **Multi-run serving benchmark harness fixes:** `vllm-project/perf-eval`.
   - **Model integration, scheduler/KV cache manager, Triton attention ops, recipes:** `vllm-project/vllm`.
   - **Pre-existing out-of-scope bugs uncovered during validation:** File standalone issues rather than expanding the performance PR diff.

## 4. Mechanism-First PR Prose & Negative Controls

- **Target `<= 60` visible lines above `<details>`:** Lead `## Overview` with the concrete physical GPU mechanism and hardware arithmetic (SM occupancy, shared memory, register spills, local-memory sectors, or wave counts) in 2–4 crisp sentences, state tradeoffs upfront, and collapse raw logs, PTX/SASS hashes, and probe scripts inside `<details>`.
- **Include negative controls:** Show targeted tests failing on `main` (or failing when the new guard/mask term is removed) alongside passing PR output.

## 5. Harness Integration Map

| Methodology Requirement | Implemented In |
|---|---|
| Cross-concurrency & warmup `cache_salt` isolation + `/metrics` APC hit/query deltas | `harness/bench_serve_interleaved.sh` (`ISOLATE_RUN_PREFIX_CACHE=1`) |
| Cold-L2 rotating-buffer (`>= 256 MiB`) single-`CUDAGraph` ABBA microbenchmark | `harness/cupti_bench_template.py` (`bench_rotating_cuda_graph`, `bench_rotating_graph`) |
| Cross-arch PTX non-regression + same-arch untouched-regime SASS equality proof | `harness/check_ptx_nonregression.py` (`compile_ptx_sha256`, `compare_untouched_sass`, `audit_sm8x_ptx_sass`) |
| Same-step sibling `[prompt] * 4` prefix-cache race & solo comparison | `harness/eval_inkling2_correctness.py` (`check_prefix_cache`) |
| Worktree-aware `.env` leak checking | `tools/check_leaks.py` (`resolve_env_file`) |
| 6-open-PR cap, 108-SM wave sweeps, `<= 60`-line PR prose budget | `AGENTS.md`, `skills/strict-maintainer-review.md` |
