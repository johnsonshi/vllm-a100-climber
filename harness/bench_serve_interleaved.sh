#!/usr/bin/env bash
# Interleaved A/B vllm bench serve runner (base / cand / cand / base) on ONE A100 GPU.
#
# Encoded best practices:
#   - Always runs from `cd /tmp` so Python's sys.path[0] never overrides PYTHONPATH.
#   - Leaves --gpu-memory-utilization UNSET (vLLM 0.34+ default extensible KV cache).
#   - Records exact IMPORTED_VLLM, GIT_HEAD, GIT_TREE, and dirty file count per arm.
#   - Warms every measured concurrency with disjoint prompts BEFORE timing and audits
#     post-warmup Triton JIT warnings.
#   - Sends a unique per-step `cache_salt` via `--extra-body` by default
#     (`ISOLATE_RUN_PREFIX_CACHE=1`, aliased as `USE_CACHE_SALT=1`) so warmups and consecutive
#     concurrencies (c=1 -> c=4 -> c=16) never contaminate each other's automatic prefix cache;
#     set `ISOLATE_RUN_PREFIX_CACHE=0` for intentional hot-prefix runs.
#   - Captures Prometheus /metrics BEFORE and AFTER each concurrency for exact per-run
#     DSpark acceptance rate and prefix-cache hit/query deltas.
set -euo pipefail

BASE_DIR="${1:?base vllm dir}"
CAND_DIR="${2:?candidate vllm dir}"
OUT_DIR="${3:?output dir}"
MODE="${4:-dspark}"   # nodraft or dspark
MODEL_DIR="${MODEL_DIR:-/mnt/nvme/hf/Inkling-2-Mini}"
PROMPTS_JSONL="${PROMPTS_JSONL:-/mnt/nvme/hf/real_prompts_128.jsonl}"
WARM_JSONL="${WARM_JSONL:-/mnt/nvme/hf/real_prompts_warm_16.jsonl}"
PORT="${PORT:-8010}"
EXTRA_SERVE_ARGS="${EXTRA_SERVE_ARGS:-}"
ISOLATE_RUN_PREFIX_CACHE="${ISOLATE_RUN_PREFIX_CACHE:-${USE_CACHE_SALT:-1}}"
USE_CACHE_SALT="$ISOLATE_RUN_PREFIX_CACHE"
RUN_ID="${RUN_ID:-$(date +%s)-$$}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "$OUT_DIR"
cd /tmp

ensure_prompts() {
  if [ -f "$PROMPTS_JSONL" ] && [ -f "$WARM_JSONL" ]; then return; fi
  python3 - "$PROMPTS_JSONL" "$WARM_JSONL" << 'PY'
import json, sys
from datasets import load_dataset

timed_out, warm_out = sys.argv[1], sys.argv[2]
ds = load_dataset("openai/gsm8k", "main", split="test")
# Disjoint slices: indices [0, 128) for timed runs, [128, 144) for warmup.
with open(timed_out, "w") as f:
    for i in range(0, min(128, len(ds))):
        f.write(json.dumps({"prompt": f"Solve this math problem carefully step by step:\n{ds[i]['question']}"}) + "\n")
with open(warm_out, "w") as f:
    for i in range(128, min(144, len(ds))):
        f.write(json.dumps({"prompt": f"Solve this math problem carefully step by step:\n{ds[i]['question']}"}) + "\n")
print(f"Wrote disjoint timed ({timed_out}) and warmup ({warm_out}) prompts")
PY
}

run_arm() {
  local tag="$1"
  local vllm_dir="$2"
  local log="$OUT_DIR/${tag}_server.log"
  echo "=== [serve_ab] Starting arm=${tag} (${vllm_dir}, mode=${MODE}) ==="
  bash "$SCRIPT_DIR/gpu_monitor.sh" sweep

  {
    PYTHONPATH="$vllm_dir" python3 -c "import vllm; print('IMPORTED_VLLM:', vllm.__file__)"
    echo "GIT_HEAD: $(git -C "$vllm_dir" rev-parse HEAD)"
    echo "GIT_TREE: $(git -C "$vllm_dir" rev-parse HEAD^{tree})"
    echo "WORKTREE_DIRTY: $(git -C "$vllm_dir" status --porcelain | wc -l | tr -d ' ')"
  } > "$log"

  local extra_args=()
  if [ "$MODE" = "dspark" ]; then
    extra_args+=(--speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}')
  fi
  if [ -n "$EXTRA_SERVE_ARGS" ]; then
    # shellcheck disable=SC2206
    extra_args+=($EXTRA_SERVE_ARGS)
  fi

  PYTHONPATH="$vllm_dir" VLLM_GPU_SYNC_CHECK=warn \
    python3 -m vllm.entrypoints.cli.main serve "$MODEL_DIR" \
    --served-model-name inkling-2-mini \
    --port "$PORT" \
    --max-model-len 131072 \
    --max-num-seqs 64 \
    --reasoning-parser inkling \
    --enable-auto-tool-choice \
    --tool-call-parser inkling \
    --no-enable-log-requests \
    "${extra_args[@]}" \
    >> "$log" 2>&1 &
  local spid=$!

  trap "kill -TERM $spid 2>/dev/null || true" RETURN

  for _ in $(seq 1 240); do
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      break
    fi
    if ! kill -0 "$spid" 2>/dev/null; then
      echo "Server died early for ${tag}:" >&2
      tail -n 60 "$log" >&2
      exit 1
    fi
    sleep 2
  done

  # Disjoint warmup covering all measured concurrencies before starting timed runs.
  for wc in 1 4 16; do
    local warm_salt_args=()
    if [ "$USE_CACHE_SALT" = "1" ]; then
      warm_salt_args=(--extra-body "{\"cache_salt\":\"${tag}-warm-c${wc}-${RUN_ID}\"}")
    fi
    PYTHONPATH="$vllm_dir" python3 -m vllm.entrypoints.cli.main bench serve \
      --backend openai-chat --endpoint /v1/chat/completions --base-url "http://127.0.0.1:${PORT}" \
      --model inkling-2-mini --tokenizer "$MODEL_DIR" \
      --dataset-name custom --dataset-path "$WARM_JSONL" \
      --custom-output-len 16 --max-concurrency "$wc" --num-prompts "$wc" --seed 1000 \
      "${warm_salt_args[@]}" \
      > "$OUT_DIR/${tag}_warm_c${wc}.log" 2>&1
  done

  local pre_lines
  pre_lines="$(wc -l < "$log" | tr -d ' ')"
  echo "$pre_lines" > "$OUT_DIR/${tag}_pre_timed_lines.txt"

  for c in 1 4 16; do
    local n_prompts=$(( c == 1 ? 8 : c == 4 ? 16 : 48 ))
    local salt_args=()
    if [ "$USE_CACHE_SALT" = "1" ]; then
      salt_args=(--extra-body "{\"cache_salt\":\"${tag}-timed-c${c}-${RUN_ID}\"}")
    fi
    echo "--- [serve_ab] ${tag} concurrency=${c} prompts=${n_prompts} cache_salt=${USE_CACHE_SALT} ---"
    curl -sf "http://127.0.0.1:${PORT}/metrics" > "$OUT_DIR/${tag}_c${c}_metrics_pre.txt" || true
    PYTHONPATH="$vllm_dir" python3 -m vllm.entrypoints.cli.main bench serve \
      --backend openai-chat \
      --endpoint /v1/chat/completions \
      --base-url "http://127.0.0.1:${PORT}" \
      --model inkling-2-mini \
      --tokenizer "$MODEL_DIR" \
      --dataset-name custom \
      --dataset-path "$PROMPTS_JSONL" \
      --custom-output-len 256 \
      --max-concurrency "$c" \
      --num-prompts "$n_prompts" \
      --seed 0 \
      "${salt_args[@]}" \
      --percentile-metrics ttft,tpot,itl,e2el \
      --metric-percentiles 50,90,99 \
      --save-result \
      --result-dir "$OUT_DIR" \
      --result-filename "${tag}_c${c}.json" \
      2>&1 | tee "$OUT_DIR/${tag}_c${c}.log"
    curl -sf "http://127.0.0.1:${PORT}/metrics" > "$OUT_DIR/${tag}_c${c}_metrics_post.txt" || true
    python3 - "$OUT_DIR/${tag}_c${c}_metrics_pre.txt" "$OUT_DIR/${tag}_c${c}_metrics_post.txt" "$OUT_DIR/${tag}_c${c}_apc_delta.txt" "$USE_CACHE_SALT" << 'PY'
import re, sys
from pathlib import Path

pre_p, post_p, out_p, salted = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
def read_metric(path: str, name: str) -> float:
    txt = Path(path).read_text() if Path(path).exists() else ""
    m = re.search(rf"^{re.escape(name)}(?:_total)?(?:\{{[^}}]*\}})?\s+([0-9eE.+-]+)", txt, re.M)
    return float(m.group(1)) if m else 0.0

dh = read_metric(post_p, "vllm:prefix_cache_hits") - read_metric(pre_p, "vllm:prefix_cache_hits")
dq = read_metric(post_p, "vllm:prefix_cache_queries") - read_metric(pre_p, "vllm:prefix_cache_queries")
rate = (100.0 * dh / dq) if dq > 0 else 0.0
line = f"prefix_cache_hits_delta={dh:.0f} queries_delta={dq:.0f} hit_rate_pct={rate:.2f} salted={salted}"
Path(out_p).write_text(line + "\n")
print(f"[serve_ab] {line}")
if salted == "1" and dh > 0:
    print(f"WARNING: unexpected prefix_cache_hits_delta={dh:.0f} while USE_CACHE_SALT=1", file=sys.stderr)
PY
  done

  # Audit post-warmup Triton JIT or GPU sync warnings during timed runs.
  tail -n +"$((pre_lines + 1))" "$log" | grep -E "JIT|triton|gpu_memory_utilization|GPU_SYNC" \
    > "$OUT_DIR/${tag}_post_warm_warnings.txt" || true

  kill -TERM "$spid" 2>/dev/null || true
  wait "$spid" 2>/dev/null || true
  trap - RETURN
  bash "$SCRIPT_DIR/gpu_monitor.sh" sweep
}

ensure_prompts
run_arm "1_base" "$BASE_DIR"
run_arm "2_cand" "$CAND_DIR"
run_arm "3_cand" "$CAND_DIR"
run_arm "4_base" "$BASE_DIR"
echo "=== [serve_ab] All 4 interleaved arms complete in $OUT_DIR ==="
