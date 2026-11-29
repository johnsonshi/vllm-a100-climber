<!-- markdownlint-disable -->

## Overview

Enable opt-in FP8 (E4M3FN) KV caching (`--kv-cache-dtype fp8` / `fp8_e4m3`) for Inkling 2 on exact **SM80** (NVIDIA A100 80 GB). On SM80, Triton lacks native `fp8e4nv` / `cvt.rn.f16x2.e4m3x2`, causing `test_attention_prologue_stores_low_precision_kv_without_touching_padding[float8_e4m3fn]` to fail on `main` and restricting A100 users to BF16 KV.

This PR adds a bit-exact software FP32→E4M3FN encoder in `ops/sconv.py` (`_fp32_to_e4m3_sw`), a packed `uint16` SM80 PTX E4M3FN→FP16(`2^-8`) loader in `ops/attention_sm90.py` (`_load_fp8_kv_sm80`, absorbing `256.0` once in `qk_scale` and output), keeps DSpark draft KV in BF16 via `Inkling2DSparkSpeculatorConfig`, and adds one sentence noting opt-in A100 FP8 KV support in `recipes/models/thinkingmachines/Inkling-2-Mini.yaml`.

- **Part 1 of 2** alongside #70582 (SM80 Triton relative attention + split-KV prefill); advances #69156.
- Complementary to #69486 (Hopper SM90 FP8 KV), #70269, #70530, and #70529; avoids #69199 (SM89 excluded).

## Claims

- **+44.4% to +58.2% higher A100 80 GB extensible KV capacity** (`--gpu-memory-utilization` unset):
  - `262K`, `max_num_seqs=32`, DSpark: `1,069,021 -> 1,691,075` tokens (**+58.2%**, `4.08x -> 6.45x`).
  - `131K`, `max_num_seqs=64`: `798,521 -> 1,192,060` (**+49.3%**) with DSpark; `950,034 -> 1,371,841` (**+44.4%**) without.
- **Fixes failing A100 FP8 prologue test on `main` & matches dequantized FP8 bit-for-bit:** `_fp32_to_e4m3_sw` matches PyTorch `float32 -> float8_e4m3fn` (`torch.equal` on `uint8`); SM80 attention matches BF16/FP16-dequantized FP8 KV with `atol=0, rtol=0`.
- **Non-SM80 unaffected:** Guarded by `SW_FP8` / `STORE_FP8_SW` (`tl.constexpr = False` default); 24/24 sampled offline PTX compilations across `sm_90`/`sm_100`/`sm_120` match identically.
- **Tradeoffs & scope:** Primary benefit is KV capacity; 4K-prompt serving output tok/s is `-0.42%` to `-2.39%` vs BF16 (NCU single-launch decode `c=16/32` is `1.26x` faster at `259.6 us`, `0/0` local-mem sectors). Accuracy: WikiText-2 PPL `12.7285 -> 12.6985`, GSM8K 5-shot strict `0.824 -> 0.824`, 2/2 NIAH (`21.8K`/`43.7K`), 242-tok teacher-forced PPL `11.0235 -> 11.0297`. Scoped strictly to exact SM80 (`cap == (8, 0)`) because `ptxas`/`cuobjdump` showed non-identical SASS and extra spills on `sm_86`/`sm_87` (and SM86/87/89 hardware was unavailable for live testing).

## Validation

Buildkite CI runs `tests/models/inkling2/` on B200 (SM100) and optional DGX Spark (SM12x), with no A100 (SM80) lane. Validated on NVIDIA A100 80 GB PCIe (CUDA 13.0, PyTorch 2.14.0+cu130, Triton 3.8.0, commit `8512e25f78`):

- **Lint & recipe schema:** `ruff format --check` (`6 files already formatted`), `ruff check` (`All checks passed!`), `Inkling-2-Mini.yaml` validated against `recipes.vllm.ai/recipe.schema.json`.
- **Unit tests:** `pytest -v tests/models/inkling2/test_core_ops.py tests/models/inkling2/test_attention.py` → **`99 passed, 129 skipped in 90.55s`** (fixes `test_attention_prologue_stores_low_precision_kv_without_touching_padding[float8_e4m3fn]`, which failed on `main` with `ValueError: type fp8e4nv not supported in this architecture`).
- **Live A100 `vllm serve` (`Inkling-2-Mini`, commit `8512e25f78`):**
  - Explicit draft `kv_cache_dtype="fp8"` fails cleanly at startup (`Value error, Inkling2 DSpark on SM80/SM12 requires BF16 draft KV`).
  - Live `262K` FP8 + DSpark serving (`1,691,075` KV tokens / `6.45x`): 2/2 NIAH passed (`21,850` & `43,662` tok), cold/warm & 4-copy same-step prefix cache exact match, multimodal + `inkling` tool calling passed, `PPL = 11.029717`.

## Details

- **FTZ-safe RNE encoder (`ops/sconv.py`):** Operates in `uint32` arithmetic directly from FP32 `y` (avoiding CUDA FTZ subnormal flush and BF16 double-rounding), clamping normals at `448.0` and preserving `+-nan -> 0x7F/0xFF`.
- **Packed `uint16` PTX decode (`ops/attention_sm90.py`):** Shifts two E4M3 bytes via `prmt.b32` into FP16 at exact scale `2^-8`, fixes `0x7F`/`0xFF` NaN via 3 predicate-free integer ops (`add.u32`, `and.b32`, `or.b32`), and folds `256.0` once into `qk_scale` and output. Caps `BLOCK_M=64, num_stages=1` (when `group <= 64`) on SM80 FP8 prefill to avoid 8-warp register spills (`-82.7%` spill stores).
- **DSpark draft KV (`speculator_config.py`):** Enforces BF16 draft KV on SM80/SM12x in both `adapt_draft_model_config` and `apply_options` because draft K/V are unnormalized.
- **AI assistance:** GitHub Copilot was used for implementation, profiling, and testing; all code, tests, and live A100 runs were reviewed and verified by hand.

<details>
<summary> Pull Request Checklist </summary>

- [x] I used vLLM's `/pr-checklist` skill. (Mandatory for agents, optional for humans).
- [x] AI assistance was used during the creation of this PR.

- [x] **Design Fit:** Minimizes impact on core components, reuses existing functionality, and justifies added complexity.
- [x] **Testing and Validation:** Validates the change and ensures any added tests are meaningful and reliable, with CI coverage or documented CI resource constraints and validation performed outside CI.
- [x] **Code Quality and Style:** Keeps code and comments clear and concise, and updates relevant documentation and examples.
- [x] **Pull Request Contents:** Includes a brief summary and relevant links, supports claims with evidence, explains root causes and implementation trade-offs, and follows the contributing guide.
</details>
