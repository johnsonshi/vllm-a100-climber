# Agent Guardrails & Workflow Rules

These rules govern every autonomous or human-assisted run in `vllm-a100-climber`.

## 1. Infrastructure & Safety Guardrails (Hard Rules)

1. **Cluster & node pools are sacred:** NEVER delete, stop, deallocate, or scale in the AKS GPU cluster or its node pools — even if a run crashes or hits errors. Only create or delete Kubernetes workload objects (`pods`, `jobs`, `configmaps`, `secrets` labeled `app.kubernetes.io/part-of=vllm-a100-climber`).
2. **Namespace scope:** Run all Kubernetes workloads exclusively in `${CLIMBER_NAMESPACE}` (`default`). Never attempt to create or delete namespaces or touch system namespaces (`kube-system`, `gatekeeper-system`).
3. **Clean start:** Before starting a campaign or phase, remove stale `vllm-a100-climber`-labeled Kubernetes resources in `default` (`bash deploy/clean_k8s.sh`). Never delete unrelated secrets or cluster objects.
4. **ACR & image pulls:** Import external container images into the configured Premium ACR in `${CLIMBER_AZ_SUBSCRIPTION}` via `az acr import`, and authenticate AKS exclusively via an **ACR token + scope map** (never admin credentials).
5. **Repo hygiene:** Never commit real cluster names, resource groups, subscriptions, ACR names, node hostnames, local user paths, credentials, or verbatim personal chat prompts into tracked files or git history. All environment identifiers live strictly in gitignored `.env`. Always keep `tools/check_leaks.py` hooks active and never bypass them with `--no-verify`.

## 2. Upstream vLLM Contribution Guardrails

Mirrors `vllm-project/vllm`'s `AGENTS.md`, `tests/AGENTS.md`, `csrc/AGENTS.md`, `.agents/skills/pr-checklist/SKILL.md`, and `.github/PULL_REQUEST_TEMPLATE.md`:

1. **NEVER open PRs (not even draft PRs) on upstream `vllm-project/vllm` without explicit user go-ahead.**
   - Every vLLM clone/worktree MUST set `git remote set-url --push upstream DISABLED` (cross-fork PRs never push to `upstream`; they point `--head <fork>:<branch>` at `--repo vllm-project/vllm --base main`).
   - Push completed branches and open draft PRs **only on the personal fork** (`${CLIMBER_VLLM_FORK}`), and save complete local `PR_DESCRIPTION.md` + raw evidence in `campaigns/<campaign>/prs/<pr-slug>/`.
   - A human must review every changed line and explicitly approve before promoting anything upstream.
2. **One clean git worktree per PR & smart PR packaging:**
   - Every PR branches cleanly off fresh `upstream/main` in its own worktree (`wt/pr1-...`, `wt/pr2-...`). Verify `git merge-tree --write-tree upstream/main HEAD` merges cleanly before submitting.
   - **Fold user-visible recipe/docs updates into the meaty feature PR** (per vLLM `AGENTS.md`) rather than submitting a small standalone YAML docs PR that risks looking frivolous.
   - **Series ordering, 6-open-PR cap & sub-repo routing:** Respect `vllm-project/vllm`'s **6-open-PR limit** for non-committers (`docs/contributing/README.md` § Pull Request Limits); route kernel and benchmark fixes directly to the owning `vllm-project` sub-repo (`vllm-project/humming`, `vllm-project/flash-attention`, `vllm-project/perf-eval`) when appropriate rather than overloading `vllm-project/vllm`. Submit smaller, opt-in/bugfix PRs as **Part 1** before larger default-path/structural perf PRs (**Part 2**). When opening a series upstream, create Part 1 -> substitute its real upstream PR `#` into Part 2 -> create Part 2 -> edit Part 1 with Part 2's real upstream PR `#`. Never leave fork PR links or fork usernames in upstream PR bodies.
3. **Exhaustive live dedup check:** Run `gh pr list --repo vllm-project/vllm --state open --search "<area>" --limit 100` (plus targeted file/arch queries and `gh issue list`) before starting each target AND right before finalizing each PR. Do not duplicate open upstream PRs; explicitly document orthogonal/complementary PRs and any open community tracking issues.
4. **Complexity, exact-SM80 scoping & anti-slop caps:**
   - Hard target cap: **<= 250 lines of production code** per PR (excluding tests/docs; mirrors vLLM's medium-complexity boundary in `pr-checklist` §1.3). Up to ~450 LOC only when isolating an arch-specific kernel avoids risk/conflicts on untouched GPUs (and justify explicitly in `## Details`).
   - **Exact SM80 gating & PTX/SASS assembly audit:** Never widen SM80-tested code to SM86/SM87/SM89 without hardware testing. Run `harness/check_ptx_nonregression.py`'s `audit_sm8x_ptx_sass()` (`triton.compile` + `ptxas -v` + `cuobjdump --dump-sass` via Triton's bundled `nvdisasm`) across `sm_80`/`sm_86`/`sm_87`; if PTX or SASS differ (or SM86/87's 100 KB smem limit alters occupancy), gate strictly to exact SM80 using tensor-local `current_platform.is_device_capability(80, device_id=tensor.device.index or 0)` (never bare `device_id=0`!).
   - **No new CLI flags, config fields, or environment variables** unless automatic hardware/shape selection is proven insufficient.
   - **Triton-first** (avoid `.cu` build-time regressions per `csrc/AGENTS.md` unless Triton cannot reach SOL).
   - Zero unrelated refactors, zero one-off benchmarks inside `tests/`, zero personal HuggingFace checkpoints in tests.
5. **Strict test, cross-platform & verification standards:**
   - Use real vLLM constructors (`VllmConfig`, `ModelConfig`, `ParallelConfig`, `SpeculativeConfig`, real attention layers/metadata/KV caches) — never `MagicMock`, `SimpleNamespace`, or private attribute patching (`tests/AGENTS.md`). Real constructors catch real production lifecycle bugs (e.g., `apply_options()` vs `adapt_draft_model_config()`).
   - After any review fix touching production code, re-run **live `vllm serve` end-to-end verification** on real weights (including CLI rejection tests for config guards) in addition to `ruff` + `pytest`, and sync the final commit SHA and numbers into `PR_DESCRIPTION.md` and the live PR body.
   - **Cross-platform test skip hygiene (mandatory!):**
     - Guard NVIDIA PTX tests via `_cap = current_platform.get_device_capability() if current_platform.is_cuda() else None` (`_cap is None or _cap.to_int() < 89`) — **NEVER** bare `current_platform.has_device_capability(89)`, because AMD ROCm GPUs (`gfx942` -> `(9, 4)`) return `True` and crash trying to compile NVIDIA inline PTX!
     - Guard CPU/non-CUDA tests that import modules with top-level Gluon/Triton (`gl.nvidia.blackwell` / `@gluon.jit`) with `@pytest.mark.skipif(not current_platform.is_cuda(), reason="requires CUDA")`.
     - Skip SM86/SM87 cleanly in parameterized FP8 tests when software FP8 is exact-SM80-only.
   - **Test edge cases that real reviewers catch:** large GQA groups (`G=128`, ensuring `BLOCK_M >= G`), single-rounded FP32 references (avoid BF16 double-rounding tolerances), NaN sign bits (`+nan -> 0x7F`, `-nan -> 0xFF`), both packed lanes (`shift=0, 1`), CUDA graph replay mutating Q/K/V + `seqlen` + `block_table`, non-contiguous row-strided tensors, empty batches (`num_actual_tokens=0`), `VLLM_BATCH_INVARIANT=True`, and headline split counts (e.g., `num_splits=16`).
   - **Never buy a green CI:** no `flaky`/reruns, no `skip`/`xfail`, no widened `atol`/`rtol`, no deleted tests.
   - Bugfixes must record verbatim raw output showing the exact targeted `pytest` command **failing on `main`** and **passing on PR**.
   - Must pass: `ruff format --check`, `ruff check` (record exact file list + `GIT_HEAD` + `GIT_TREE`), `VLLM_GPU_SYNC_CHECK=error`, and offline SM90/SM100/SM120 PTX non-regression replay (full 64-hex SHA-256 digests with DWARF stripping).
   - Include `Co-authored-by:` and `Signed-off-by:` trailers in commits.
6. **Mandatory vLLM PR template, `<= 60`-line visible prose budget & reproducible evidence:**
   - Follow `.github/PULL_REQUEST_TEMPLATE.md` **verbatim**: `## Overview` (lead with the physical GPU mechanism + SM/bandwidth/rounding math in 2–4 crisp sentences + **bullet-point list** of related upstream PRs/issues, never a wall-of-text paragraph!), `## Claims` (tradeoffs, caveats, and exact scopes upfront!), `## Validation` (document exact Buildkite CI lane coverage gap from `.buildkite/`, paste verbatim `pytest` summary lines with durations & commit/tree SHAs, and include literal runnable commands + datasets), `## Details` (proactive "Design Decisions & Rationale" answering every maintainer "why" question + 100-PR dedup audit), and `<details><summary> Pull Request Checklist </summary>`.
   - **Cap visible prose above `<details>` at `<= 60` crisp lines** (cut bold-heavy bullet walls; collapse raw logs, probe scripts, PTX/SASS hashes, and assembly audits inside `<details>`). Strip ALL internal harness jargon (`Pass 2`/`Pass 4`, `Node 0`/`Node 1`, `vllm-a100-climber`, fork `#2`/`#3` refs).
   - **Reconcile every number before publishing:** compute table means from unrounded arm JSONs before rounding; never label `l1tex__t_sectors_pipe_lsu_mem_local_op_{ld,st}.sum` as "spills" without compiler/PTX proof (call them local-memory sectors); distinguish real-weight runs from synthetic tensor probes and offline PTX/SASS from live A100 runs.

## 3. Optimization, Profiling & Anti-Local-Minima Protocol

1. **vLLM 0.34+ Extensible KV Cache & Warning Hygiene:**
   - **Always leave `--gpu-memory-utilization` UNSET** on all `vllm serve` and decode/prefix/DSpark `vllm bench forward` runs so vLLM 0.34+'s extensible KV cache uses measured free VRAM with **0 `gpu_memory_utilization` warnings** (passing `0.90` throws warnings and wastes ~6 GiB on A100 80 GB). Only pass `--kv-cache-memory-bytes 42949672960` on large eager `bench forward` prefill captures (`prefill_4k`/`8k`/`16k`) where `capture.py` clones an extra eager tensor.
   - Audit **every** startup `WARNING` line — never blindly "fix" a warning without checking its KV capacity side effect (e.g., raising `--max-num-batched-tokens` from `2048` to `8192` on Inkling 2 halves reported KV capacity due to `#69715`).
2. **`PYTHONPATH` & Profiling Trap Guardrails:**
   - **Always `cd /tmp`** before running `vllm` or Python probes with `PYTHONPATH=<worktree>` — running inside a vLLM repo puts `""` in `sys.path[0]` and silently imports the wrong checkout! Always log `IMPORTED_VLLM`, `GIT_HEAD`, `GIT_TREE`, and dirty file count in every benchmark arm.
   - **Always pass `--clock-control none` to `ncu`** (`harness/ncu_compare.py`) — default `--clock-control base` locks A100 SM clocks to 1095 MHz while keeping HBM2e at 1512 MHz, artificially slowing compute/unpack-heavy kernels (like SW FP8) by ~29%. Always parse `ncu --csv` with Python `csv.DictReader` (never `awk -F,`, which breaks on quoted comma-separated numbers).
   - **Watch for synthetic `bench forward` MoE expert-routing drift:** When comparing different KV dtypes (BF16 vs FP8), quantization changes MoE router choices on random KV tensors, causing synthetic `bench forward` step time to swing even when the attention kernel is faster. Always verify kernel deltas via `ncu`/`nsys` AND real serving!
   - **Always isolate serving benchmark steps with per-step `cache_salt` (`ISOLATE_RUN_PREFIX_CACHE=1` / `USE_CACHE_SALT=1` default in `harness/bench_serve_interleaved.sh`)** so consecutive concurrencies (`c=1 -> c=4 -> c=16`) and warmups never silently hit earlier prompts in APC (opt out via `ISOLATE_RUN_PREFIX_CACHE=0` only for intentional hot-prefix workloads), and record `vllm:prefix_cache_hits` / `vllm:prefix_cache_queries` deltas per step. Also include same-step sibling prefix tests (`[prompt]*4` in one batch vs solo run in `harness/eval_inkling2_correctness.py`) to catch in-place state races (`#70473`).
   - **For 5-15 us micro-kernels, use `bench_rotating_cuda_graph()`** (`>= 256 MiB` rotating input replicas in one CUDA graph with optional interleaved `base`/`cand` ABBA rounds) to avoid per-replay `cudaEvent` + `l2_flush` jitter, and run `compile_sass_sha256()` / `compare_untouched_sass()` for same-arch SM80 untouched-regime SASS equality proofs.
3. **Discovery first (real weights + 108-SM wave-cliff sweeps):** See `skills/upstream-pr-discovery-playbook.md`. Profile with `vllm bench forward --load-format auto --profile-dir` + `nsys` across decode, DSpark verify, prefill, prefix-hit, and non-power-of-two batch sweeps (`24, 28, 32, 36, 40, 48, 56`) around A100's 108 SMs. Rank bottlenecks by **% of total GPU time (Amdahl's law)** and **% of A100 SOL**.
4. **SOL-guided optimization:** Compute achieved GB/s or TFLOPS against A100 PCIe SOL before tuning. If a kernel is already >80% of memory/compute SOL, do not waste iterations on block/warp sweeps — pivot directly to **fusion** (fewer HBM passes) or **smaller data** (e.g., FP8 KV).
5. **3-strike plateau breaker:** Log every single attempt in `experiments.tsv` (1 concrete hypothesis per commit; keep if faster & clean, `git reset --hard` if not). If 3 consecutive attempts improve kernel latency by `< 2%`, stop knob-tuning and make **one structural pivot** (new algorithm / wider fusion / CUDA C++). If that stalls, graduate the best commit (if above bar) or drop the target and move to the next queue item.
6. **Statistical bar:** Interleave `base / cand / cand / base` on the **same A100** (Node 1) with throttle monitoring active. Reject any claim where the improvement is `< 3x` the `base-vs-base` noise spread or regresses another major concurrency/context regime (or explicitly frame capacity-first features honestly around their measured throughput tradeoff).
7. **Timebox & circuit breaker:** Max ~2.5–3 hours per target; 5 consecutive crashes/IMAs triggers `debug-ima` capture, revert, and skip to next target.

## 4. Multi-Persona Verification Gate

Before any branch becomes a fork draft PR or upstream submission, run **independent fresh review passes** (looping until every reviewer returns explicit `APPROVE`):
1. **Kernel Builder (Node 0):** Implements the change, passes isolated NCU (`--clock-control none`) + `nsys` + unit tests + boundary/padding/strided/CUDA-graph/NaN tests + `sm_80/86/87` PTX/SASS audit.
2. **Independent Verifier (Node 1, Zero Trust):** Fresh checkout (verifying matching `GIT_TREE` & `0 dirty files`) runs full `pytest`, full-warmed interleaved `vllm bench serve` (DSpark on & off, pre/post `/metrics`), `vllm bench forward` (`VLLM_GPU_SYNC_CHECK=error`), GSM8K + WikiText-2 PPL + NIAH + prefix-cache + DSpark acceptance + multimodal/reasoning/tool smoke + offline SM90/SM100/SM120 full SHA-256 PTX check.
3. **5-Angle Strict Review Panel (`skills/strict-maintainer-review.md`):**
   - **Strict Code Reviewer:** line-by-line math, bounds, `int64`, `device_id`, `G>64`, CUDA graph, ROCm/CPU/SM86 test skip safety.
   - **Skeptical Maintainer / Provenance Auditor:** exact `GIT_TREE` match, verbatim `pytest`/NCU/NSYS/serving numbers, unrounded-then-rounded arithmetic, raw CSV/JSON provenance.
   - **vLLM Template & Policy Gatekeeper:** `.github/PULL_REQUEST_TEMPLATE.md`, `AGENTS.md`, `/pr-checklist`, Buildkite CI lane gap, user-visible docs, 100-PR live dedup.
   - **Kernel Maintainer (Diff vs Rationale):** verifies every non-obvious diff hunk & design choice ("why we did it this way") is proactively explained in `## Details`.
   - **Cold First-Time Reader:** strips internal jargon, checks 60-second scannability, bulleted related PRs/issues, and upfront tradeoff honesty.

## 5. Post-Submission Review & CI Hygiene

1. **Real-constructor review fixes & live re-verification:** Never leave `SimpleNamespace`/`MagicMock` stubs in tests (`tests/AGENTS.md`). Whenever a review fix touches production code, re-run live A100 `vllm serve` end-to-end verification (including CLI error paths for config guards) in addition to `ruff` and `pytest`, and update the PR description with final-commit numbers.
2. **Inline review thread hygiene & clean rebases:** Reply inline inside review threads (never disconnected top-level PR comments) with fix commit SHAs and verification results, resolve addressed threads cleanly once verified, and rebase cleanly onto `upstream/main` rather than accumulating merge commits.
3. **CI policy compliance:** Respect upstream CI gating rules (e.g., never request `ready` / `verified` CI labels from an AI agent when `pre-run-check` prohibits automated label requests). Keep all contributor-controlled checks (`DCO` / `Signed-off-by:`, recipe schema validation) green.
