<!-- markdownlint-disable -->

## Overview

Enable opt-in FP8 (E4M3FN) KV caching (`--kv-cache-dtype fp8` / `fp8_e4m3`) for Inkling 2 on **Ampere and Ada (SM80, SM86, SM89)**. Below SM89 (`not current_platform.supports_fp8()`), Triton lacks native `fp8e4nv` / `cvt.rn.f16x2.e4m3x2`, causing `test_attention_prologue_stores_low_precision_kv_without_touching_padding[float8_e4m3fn]` to fail on `main` and restricting Ampere users to BF16 KV.

This PR adds a 6-op saturating RNE software FP32→E4M3FN encoder in `ops/sconv.py` (`_fp32_to_e4m3_sw`), a packed `uint16` E4M3FN→FP16(`2^-8`) decode branch in `ops/attention_sm90.py` (`_load_fp8_kv`, rescaling `K` via `softmax_scale *= 256.0` and `V` via `l_i * (1/256)`), enables native FP8 KV on SM89 and software FP8 KV on SM80/SM86, enforces BF16 DSpark draft KV via `Inkling2DSparkSpeculatorConfig.apply_options()`, and updates the Ampere/Ada note in `recipes/models/thinkingmachines/Inkling-2-Mini.yaml`.

- **Part 1 of 2** alongside #70582 (SM80 Triton relative attention + split-KV prefill); advances #69156.
- Complementary to #69486 (Hopper SM90 FP8 KV), #70269, #70530, and #70529.

## Claims

- **Higher A100 80 GB extensible KV capacity** (`--gpu-memory-utilization` unset; capacity delta depends on `--max-num-batched-tokens` due to conv-state padding):
  - `262K`, `--max-num-seqs 32`, `--max-num-batched-tokens 2048`, DSpark: `1,069,021 -> 1,691,075` tokens (**+58.2%**, `4.08x -> 6.45x`).
  - `131K`, `--max-num-seqs 64`, `--max-num-batched-tokens 2048`: `798,521 -> 1,192,060` (**+49.3%**) with DSpark; `950,034 -> 1,371,841` (**+44.4%**) without.
  - `131K`, `--max-num-seqs 64`, `--max-num-batched-tokens 8192` (no DSpark): `384,189 -> 467,531` (**+21.7%**).
- **Fixes failing Ampere FP8 prologue test on `main` & matches dequantized FP8 bit-for-bit on finite values:** `_fp32_to_e4m3_sw` matches `x.clamp(-448, 448).to(float8_e4m3fn)` bit-for-bit (`torch.equal` on `uint8`); attention matches BF16/FP16-dequantized FP8 KV (`atol=0, rtol=0`) across `test_portable_attention_dequantizes_kv_before_mma`.
- **Non-SM8x PTX unaffected:** `18/18` sampled offline `_rel_attention_kernel` PTX SHA-256 digests across `sm_90`/`sm_100`/`sm_120` (`bf16` and `fp8e4nv`) match `main` identically.
- **Performance & quality tradeoffs:**
  - Single-launch A100 NCU (`--clock-control none`, `b50266fb35`): `decode_c16_full` `326.9 -> 235.5 us` (**1.39x**), `decode_c32_full` `653.3 -> 477.3 us` (**1.37x**), `verify_c16_full` `410.1 -> 315.2 us` (**1.30x**, regs `255 -> 242`, `0/0` local-mem sectors).
  - Salted 4K `c=16` DSpark A100 serving (`--max-num-batched-tokens 2048`, `apc_hits=0`): output tok/s `263.91 -> 258.23` (`-2.15%`), TPOT p50 `41.95 -> 42.02 ms`, DSpark `mean_acc_len` `3.017 -> 3.006`.
  - Quality on A100: WikiText-2 PPL `12.7285 -> 12.6985`, GSM8K 5-shot strict `0.824 -> 0.824` (and `0.836 -> 0.824 ± 0.024` independently verified by @devanshi-code18, with batch invariance holding on top of #70529), 2/2 NIAH (`21.8K`/`43.7K`), 242-tok teacher-forced PPL `11.0235 -> 11.0297`.
  - Verified on SM86 (2x A40 TP=2, DSpark) by @cjm288-gif (`+38%` KV capacity `604,854 -> 836,511`, WikiText-2 PPL `5.4387 -> 5.4286`, 0-6% faster decode).

## Validation

Buildkite CI covers B200 (`(B200) Inkling` passed) and MI355 (`(MI355) Inkling` passed), with no A100/A40 CI lane. Validated on two independent NVIDIA A100 80 GB PCIe hosts (CUDA 13.0, PyTorch 2.14.0+cu130, Triton 3.8.0, commit `b50266fb35`):

- **Lint & recipe schema:** `ruff format --check` (`6 files already formatted`), `ruff check` (`All checks passed!`), `Recipes / Validate` & `GitHub pre-commit check` passed.
- **Unit tests (both A100s):** `pytest -q tests/models/inkling2` → **`93 passed, 143 skipped`** (`85.8s` / `85.7s`), fixing `main`'s failing `test_attention_prologue_stores_low_precision_kv_without_touching_padding[float8_e4m3fn]` and running all 20 cases of `test_portable_attention_dequantizes_kv_before_mma` on SM80.
- **Live A100 `vllm serve` (`Inkling-2-Mini`, commit `b50266fb35`):**
  - Explicit draft `kv_cache_dtype="fp8"` fails cleanly at startup (`Value error, Inkling2 DSpark requires BF16 draft KV`).
  - Live `262K` FP8 + DSpark serving (`1,691,075` KV tokens / `6.45x`): 2/2 NIAH passed (`21,850` & `43,662` tok), cold/warm prefix cache exact match (`391`, `+640` hit tok), multimodal + `inkling` tool calling passed, DSpark `mean_acceptance_length = 2.765`, teacher-forced `PPL = 11.029717`.

## Details

- **Software FP32→E4M3FN encoder (`ops/sconv.py`):** Clamps magnitude to `448.0` (`0x43E00000`, saturating Inf/NaN so `0x7F`/`0xFF` never enters the cache); normals rebias `127 -> 7` with RNE; subnormals add `16384.0` (`2^14`, ULP `2^-9`) and subtract `0x46800000` for FTZ-safe RNE rounding in 2 ops.
- **Software E4M3FN decode (`ops/attention_sm90.py`):** Selected automatically when `ptr.dtype.element_ty == tl.uint8` (`not current_platform.supports_fp8()`), shifting E4M3 bytes via `prmt.b32` into FP16 at `2^-8` scale, rescaling `K` via `softmax_scale *= 256.0` and `V` via `l_i * (1/256)` (`BLOCK_M <= 64`, `num_stages=1` at `BLOCK_M=64`).
- **Acknowledgements:** Big thanks to @gau-nernst for simplifying the SM8x quant/dequant kernels and extending support to SM86/SM89 (`e94f0ff176`), @cjm288-gif for testing on 2x A40 and proposing SM86 support, and @devanshi-code18 for independent A100 GSM8K, batch-invariance, and capacity-flag verification.
- **AI assistance:** GitHub Copilot was used for initial implementation, profiling, and testing, and Claude Opus 5.5 assisted on `e94f0ff176`; all code, tests, and live A100 runs were reviewed and verified.

<details>
<summary> Pull Request Checklist </summary>

- [x] I used vLLM's `/pr-checklist` skill. (Mandatory for agents, optional for humans).
- [x] AI assistance was used during the creation of this PR.

- [x] **Design Fit:** Minimizes impact on core components, reuses existing functionality, and justifies added complexity.
- [x] **Testing and Validation:** Validates the change and ensures any added tests are meaningful and reliable, with CI coverage or documented CI resource constraints and validation performed outside CI.
- [x] **Code Quality and Style:** Keeps code and comments clear and concise, and updates relevant documentation and examples.
- [x] **Pull Request Contents:** Includes a brief summary and relevant links, supports claims with evidence, explains root causes and implementation trade-offs, and follows the contributing guide.
</details>
