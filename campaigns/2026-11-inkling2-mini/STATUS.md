# Live Status: 2026-11-inkling2-mini

- **Updated (UTC):** 2026-11-29T04:28:00Z
- **Current Phase:** Published 2-Part Series Upstream on `vllm-project/vllm` (`#70581` + `#70582`)
- **Node 0 (`inkling-dev-0`):** Idle & clean (`0 MiB` VRAM, A100 80GB PCIe)
- **Node 1 (`inkling-eval-1`):** Idle & clean (`0 MiB` VRAM, A100 80GB PCIe, independent verifier)
- **Live Upstream PRs on `vllm-project/vllm`:** 2 (`#70581` Part 1 + `#70582` Part 2, both `MERGEABLE`)

## Completed Deliverables (2-Part Upstream Series on `vllm-project/vllm`)
- [x] **Part 1 — `opt/sm80-fp8-kv` (`06cda1c962`, tree `c4cfdd6c`)** — Upstream PR `vllm-project/vllm#70581` | **Code Review: `APPROVE` | Maintainer Audit: `APPROVE` | Recipe JSON-Schema: `PASSED`**
  - Combines SM80 FP8 (E4M3) KV cache (`+167/-10` prod, `+526/-3` tests) + verified A100 80 GB deployment docs (`+44/-9` in `recipes/models/thinkingmachines/Inkling-2-Mini.yaml`, satisfying `AGENTS.md` user-visible docs requirement).
  - Strictly exact SM80 (`cap == (8, 0)` + tensor-local `device_id`), justified by `ptxas`/`cuobjdump` audit across 21 `sm_80/sm_86/sm_87` variants (`ALL_PTX_IDENTICAL=False`, `ALL_SASS_IDENTICAL=False`), DSpark draft KV kept in BF16, **101 passed / 129 skipped** on both A100s, **24/24** sampled Hopper/Blackwell/SM120 PTX variants byte-identical, matched 262K DSpark capacity **+58.2%** (`1,069,021 -> 1,691,075` tokens).
- [x] **Part 2 — `opt/sm80-rel-attention` (`98a1e9937d`, tree `f54fe32b`)** — Upstream PR `vllm-project/vllm#70582` | **Code Review: `APPROVE` | Maintainer Audit: `APPROVE`**
  - Isolated SM80 BF16/FP16 kernel in `ops/attention_sm80.py` (`+677/-0` prod, `+620/-8` tests); `_rel_attention_kernel` in `ops/attention_sm90.py` is 100% untouched (**18/18** sampled Hopper/Blackwell/SM120 PTX full SHA-256 digests match identically).
  - **131 passed / 41 skipped** on both A100s; `prefix_128_64k` forward **1.92x** (`-47.81%`), `verify_c16_full` NCU **1.16x** (`4.18M -> 0` local-mem sectors), NSYS `_rel_attention` **-45.4%** & `_gate_sink_kernel` `240 -> 0` calls, DSpark hot-prefix `prefix32k` **+9.21% tok/s**, `0.0` teacher-forced logprob diff (242 tokens).
- [x] **Archived standalone recipe (`docs/inkling2-mini-a100-recipe`)** — folded into Part 1 (`#70581`) so the A100 deployment guide ships with the user-visible A100 FP8 KV feature rather than as a small standalone YAML PR.

## Queue
- [x] Phase 0–3: Provisioned both A100 pods, profiled real weights, deduped upstream PRs (`#69486`, `#69711`, `#69976`, `#70471`), built & verified 3 independent fork-only draft PRs
- [x] Pass 3–4 Autonomous Strict Review & Verification Loop: `sm_80/86/87` PTX+SASS audit, isolated `ops/attention_sm80.py`, fixed all code/test/ROCm/SM86/CPU/provenance findings, re-verified on both A100s, achieved **4/4 `APPROVE`** across fresh strict code & maintainer reviewers, swept both A100 pods to `0 MiB` VRAM
