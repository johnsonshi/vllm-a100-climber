<!-- markdownlint-disable -->

## Overview

Optimize Inkling 2's Triton relative-bias attention (`ops/attention_sm90.py`, gated by `IS_SM8X: tl.constexpr = False`) and add fused/split-KV Triton prefill on **Ampere and Ada (SM80, SM86, SM89)** for both **BF16/FP16 and FP8 KV** (#70581), while preserving identical compiled PTX on Hopper, Blackwell, and SM12x.

On SM8x, Inkling 2's fallback to `_rel_attention_kernel` issues uncoalesced BF16 `K` loads (`N` innermost), gathers `block_table` per key token even when `PAGE % BLOCK_N == 0`, evaluates masks and `rel_logits` on >98% interior blocks at 64K, hits `4.18M` local-memory sectors on BF16 DSpark verify (`BM=32, BN=128`), and launches only 32 CTAs across 108 A100 SMs on `128@64K` cached-prefix prefill with a separate `_gate_sink_kernel`.

- **Part 2 of 2** following merged #70581 (Ampere/Ada FP8 KV cache); advances #69156.
- Complementary to #69711 (Hopper prefill), #70034 (split-KV decode), #70269, and #70530; disables both `IS_SM8X` and split-KV prefill under `VLLM_BATCH_INVARIANT` for compatibility with #70529.

## Claims

- **Long-context cached-prefix forward speedups (A100 80 GB, real `Inkling-2-Mini` weights, `VLLM_GPU_SYNC_CHECK=error`, commit `8846883845`):**
  - **BF16 KV:** `128@64K` `72.91 -> 37.50 ms` (**1.94x, -48.57%**), `512@64K` `100.46 -> 82.18 ms` (**1.22x**), `128@16K` `40.31 -> 31.41 ms` (**1.28x**), `2048@32K` `272.23 -> 237.15 ms` (**1.15x**), `ver16@8K` `28.23 -> 27.81 ms` (`1.02x`), `dec16@8K` flat (`15.91 -> 15.93 ms`).
  - **FP8 KV (`--kv-cache-dtype fp8`):** `128@64K` `73.26 -> 41.58 ms` (**1.76x, -43.24%**), `512@64K` `110.86 -> 97.69 ms` (**1.13x**), `128@16K` `39.94 -> 33.01 ms` (**1.21x**), `2048@32K` `292.75 -> 269.30 ms` (**1.09x**), `dec16@8K` `14.86 -> 14.76 ms`, `ver16@8K` `27.58 -> 27.47 ms`.
- **Single-launch NCU (`--clock-control none`, A100 80 GB):**
  - `p128_64k_s1` (before 16-split): BF16 `5,532.7 -> 2,957.1 us` (**1.87x**), FP8 `5,607.7 -> 4,168.3 us` (**1.35x**).
  - `verify_c16` (`16x8@8K`): BF16 `410.9 -> 339.2 us` (**1.21x**, regs `255 -> 168`, local-mem sectors `4.18M -> 81.9K`, `-98.0%`); FP8 `317.7 -> 290.7 us` (**1.09x**, regs `242 -> 221`, `0/0` local-mem).
  - `decode_c16` (`16x1@8K`): FP8 `236.6 -> 208.7 us` (**1.13x**, smem `74.8 -> 39.9 KB`, `0/0` local-mem); BF16 `333.7 -> 332.6 us` (`160 -> 128` regs, smem `78.8 -> 42.0 KB`).
- **Non-SM8x PTX unaffected & quality tradeoffs:**
  - `IS_SM8X=False` preserves the original loop verbatim: **18/18** sampled offline PTX SHA-256 digests match `main` across `sm_90`/`sm_100`/`sm_120` (`bf16` and `fp8e4nv`).
  - Uses `num_stages=2` (`1` on software FP8 `BM=64`) to stay within SM86/SM89's 100 KB shared memory limit (offline `triton.compile` verified on `sm_80`/`sm_86`/`sm_89`; live hardware tested on A100 SM80).
  - Quality: 242-token teacher-forced PPL matches baseline (`11.0235` BF16 / `11.0297` FP8); on longer 3,000-token prompts BF16 accumulation order shifts slightly (`max |dlogprob| 0.29`, PPL `22.019 -> 22.025`, GSM8K-250 5-shot `0.836 -> 0.840 ± 0.024`, independently verified by @devanshi-code18).

## Validation

Buildkite CI covers B200 (SM100) and MI355, with no SM8x CI lane. Validated on two independent NVIDIA A100 80 GB PCIe hosts (CUDA 13.0, PyTorch 2.14.0+cu130, Triton 3.8.0, commit `8846883845`):

- **Lint:** `ruff format --check` (`4 files already formatted`) and `ruff check` (`All checks passed!`).
- **Unit tests (both A100s):** `pytest -q tests/models/inkling2` → **`200 passed, 49 skipped`** (`200.0s` / `194.5s`), including all `20/20` `test_portable_attention_dequantizes_kv_before_mma` (`atol=0, rtol=0`), `test_plan_triton_prefill_splits`, and `12/12` `test_rel_prefill_split_kv` (BF16 + FP8, `splits=1/4/16`, local & full).
- **Live A100 `vllm serve` (`Inkling-2-Mini`, `--gpu-memory-utilization` unset, DSpark, commit `8846883845`):**
  - **BF16 131K (`798,003` KV tok / `6.09x`):** 2/2 NIAH (`21.8K`/`43.7K`), cold/warm + 4-copy same-step prefix match (`391`, `+704` hit tok), multimodal + `inkling` tools, `mean_acc_len = 2.911`, `PPL = 11.023485`.
  - **FP8 262K (`1,690,106` KV tok / `6.45x`):** 2/2 NIAH (`21.8K`/`43.7K`), cold/warm + 4-copy same-step prefix match (`391`, `+640` hit tok), multimodal + `inkling` tools, `mean_acc_len = 2.815`, `PPL = 11.029717`.

## Details

- **Kernel & split-KV prefill:** Unified `_sm8x_kv_loop` inside `ops/attention_sm90.py` handles BF16/FP16 (coalesced `[BLOCK_N, D]` `K` loads) and FP8 KV (`_load_fp8_kv`), scalar `block_table` lookup when `PAGE % BLOCK_N == 0`, and two-phase `WINDOW == 0` skipping masks/`rel_logits` for interior `dist >= E` blocks (`fast_iters >= 4`). Prefill on SM8x reuses `rel_decode_attention` / `_decode_attention` directly (no duplicated combine launcher) with FP8-aware `plan_triton_prefill_splits` (`{1, 2, 4, 8, 16}`, capped at 256 MiB workspace).
- **Acknowledgements:** Thanks to @devanshi-code18 for the thorough A100 review, catching the `VLLM_BATCH_INVARIANT` interaction with #70529, noting FP8 KV composition with #70581, and checking 3K-token logprobs & GSM8K.
- **AI assistance:** GitHub Copilot was used for implementation, profiling, and testing; all code, tests, and live A100 runs were reviewed and verified.

<details>
<summary> Pull Request Checklist </summary>

- [x] I used vLLM's `/pr-checklist` skill. (Mandatory for agents, optional for humans).
- [x] AI assistance was used during the creation of this PR.

- [x] **Design Fit:** Minimizes impact on core components, reuses existing functionality, and justifies added complexity.
- [x] **Testing and Validation:** Validates the change and ensures any added tests are meaningful and reliable, with CI coverage or documented CI resource constraints and validation performed outside CI.
- [x] **Code Quality and Style:** Keeps code and comments clear and concise, and updates relevant documentation and examples.
- [x] **Pull Request Contents:** Includes a brief summary and relevant links, supports claims with evidence, explains root causes and implementation trade-offs, and follows the contributing guide.
</details>
