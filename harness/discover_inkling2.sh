#!/usr/bin/env bash
# Run vllm bench forward --load-format auto --profile-dir on Inkling 2 Mini (real weights, TP=1).
#
# Encoded best practices:
#   - Always `cd /tmp` so sys.path[0] == "" never overrides PYTHONPATH.
#   - Leave --gpu-memory-utilization UNSET (vLLM 0.34+ extensible KV cache).
#     Note: for large eager prefill captures (prefill_4k/8k/16k), pass
#     PREFILL_KV_BYTES=42949672960 (--kv-cache-memory-bytes) to leave headroom for
#     bench forward/capture.py's extra eager tensor clone.
#   - Log exact IMPORTED_VLLM, GIT_HEAD, and GIT_TREE per run.
#
# Usage:
#   bash harness/discover_inkling2.sh dev  /mnt/nvme/vllm /mnt/nvme/results/discover_dev
#   bash harness/discover_inkling2.sh eval /mnt/nvme/vllm /mnt/nvme/results/discover_eval
set -euo pipefail

ROLE="${1:?role dev|eval}"
VLLM_DIR="${2:-/mnt/nvme/vllm}"
OUT_DIR="${3:-/mnt/nvme/results/discover_${ROLE}}"
MODEL_DIR="${MODEL_DIR:-/mnt/nvme/hf/Inkling-2-Mini}"
PREFILL_KV_BYTES="${PREFILL_KV_BYTES:-42949672960}"

mkdir -p "$OUT_DIR"
export PYTHONPATH="$VLLM_DIR:${PYTHONPATH:-}"
cd /tmp

{
  python3 -c "import vllm; print('IMPORTED_VLLM:', vllm.__file__)"
  echo "GIT_HEAD: $(git -C "$VLLM_DIR" rev-parse HEAD)"
  echo "GIT_TREE: $(git -C "$VLLM_DIR" rev-parse HEAD^{tree})"
} | tee "$OUT_DIR/provenance.txt"

if [ "$ROLE" = "dev" ]; then
  echo "[discover:dev] Running decode + DSpark verify forward profiles (real weights)..."
  VLLM_GPU_SYNC_CHECK=error python3 -m vllm.entrypoints.cli.main bench forward \
    --model "$MODEL_DIR" \
    --load-format auto \
    --max-model-len 131072 \
    --max-num-batched-tokens 8192 \
    --max-num-seqs 64 \
    --kv-len-jitter 0 \
    --iters 15 --samples 5 \
    --case decode_c1_8k=1*1@8192 \
    --case decode_c4_8k=4*1@8192 \
    --case decode_c16_8k=16*1@8192 \
    --case decode_c1_64k=1*1@65536 \
    --profile-dir "$OUT_DIR/nodraft" \
    --output-json "$OUT_DIR/nodraft_summary.json" 2>&1 | tee "$OUT_DIR/nodraft.log"

  VLLM_GPU_SYNC_CHECK=error python3 -m vllm.entrypoints.cli.main bench forward \
    --model "$MODEL_DIR" \
    --load-format auto \
    --max-model-len 131072 \
    --max-num-batched-tokens 8192 \
    --max-num-seqs 64 \
    --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}' \
    --kv-len-jitter 0 \
    --iters 15 --samples 5 \
    --case verify_c1_8k=1*8@8192:7 \
    --case verify_c4_8k=4*8@8192:7 \
    --case verify_c16_8k=16*8@8192:7 \
    --profile-dir "$OUT_DIR/dspark" \
    --output-json "$OUT_DIR/dspark_summary.json" 2>&1 | tee "$OUT_DIR/dspark.log"

elif [ "$ROLE" = "eval" ]; then
  echo "[discover:eval] Running prefill + prefix-hit chunked prefill forward profiles (real weights)..."
  VLLM_GPU_SYNC_CHECK=error python3 -m vllm.entrypoints.cli.main bench forward \
    --model "$MODEL_DIR" \
    --load-format auto \
    --max-model-len 131072 \
    --max-num-batched-tokens 16384 \
    --max-num-seqs 64 \
    --kv-cache-memory-bytes "$PREFILL_KV_BYTES" \
    --kv-len-jitter 0 \
    --iters 10 --samples 5 \
    --case prefill_1k=1024 \
    --case prefill_4k=4096 \
    --case prefill_16k=16384 \
    --case prefix_hit_512_at_64k=512@65536 \
    --case mix_4k_dec8=4096,8*1@8192 \
    --profile-dir "$OUT_DIR/prefill" \
    --output-json "$OUT_DIR/prefill_summary.json" 2>&1 | tee "$OUT_DIR/prefill.log"
else
  echo "Unknown role: $ROLE (expected dev or eval)" >&2
  exit 2
fi

echo "[discover:${ROLE}] Complete. Results in $OUT_DIR"
