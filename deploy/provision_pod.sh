#!/usr/bin/env bash
# Provision one A100 worker pod: vLLM editable source checkout (with upstream push DISABLED),
# dev/profiling/eval tools (nsys/ncu check, lm-eval, pre-commit), and cached Inkling-2-Mini weights.
set -euo pipefail

WORK_ROOT="/mnt/nvme/climber"
VLLM_DIR="/mnt/nvme/vllm"
WT_DIR="/mnt/nvme/vllm-wt"
MODEL_DIR="/mnt/nvme/hf/Inkling-2-Mini"
MODEL_ID="thinkingmachines/Inkling-2-Mini"

mkdir -p "$WORK_ROOT" "$WT_DIR" /mnt/nvme/hf /mnt/nvme/cache /mnt/nvme/results

echo "=== [1/6] Hardware & Container Environment ==="
nvidia-smi --query-gpu=name,memory.total,driver_version,clocks.max.sm,clocks.max.mem,power.limit --format=csv
df -h /mnt/nvme
which python3 uv git gh nsys ncu || true
python3 - << 'PY'
import torch, triton
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "triton:", triton.__version__)
print("device:", torch.cuda.get_device_name(0), "cap:", torch.cuda.get_device_capability(0))
for mod in ("vllm", "flashinfer", "humming", "transformers"):
    try:
        m = __import__(mod)
        print(f"  {mod}: {getattr(m, '__version__', 'installed')} ({getattr(m, '__file__', '')})")
    except Exception as e:
        print(f"  {mod}: MISSING ({e})")
PY

echo "=== [1.5/6] Install git, curl, procps, pytest ==="
export DEBIAN_FRONTEND=noninteractive
if ! command -v git >/dev/null 2>&1 || ! command -v curl >/dev/null 2>&1; then
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends git curl ca-certificates procps gnupg2 >/dev/null
fi
if ! python3 -c "import pytest" >/dev/null 2>&1; then
  uv pip install --system pytest pytest-asyncio >/dev/null
fi

echo "=== [2/6] Clone/Sync Canonical vLLM Checkout (upstream push DISABLED) ==="
if [ ! -d "$VLLM_DIR/.git" ]; then
  git clone --filter=blob:none https://github.com/vllm-project/vllm.git "$VLLM_DIR"
  git -C "$VLLM_DIR" remote rename origin upstream
fi
git -C "$VLLM_DIR" remote set-url --push upstream DISABLED
git -C "$VLLM_DIR" fetch upstream main --depth=1 || git -C "$VLLM_DIR" fetch upstream main
git -C "$VLLM_DIR" checkout -B main upstream/main
git -C "$VLLM_DIR" remote -v
echo "vLLM HEAD: $(git -C "$VLLM_DIR" rev-parse --short HEAD) ($(git -C "$VLLM_DIR" log -1 --format=%s))"

echo "=== [3/6] Editable Python Overlay for vLLM (preserving precompiled extensions) ==="
# Check where vllm is installed in the container image and link editable source over Python files
# (fast: avoids rebuilding C++ extensions while running exact upstream main Python/Triton code).
python3 - << 'PY'
import os, shutil, subprocess, sys
import vllm
pkg_dir = os.path.dirname(vllm.__file__)
src_pkg = "/mnt/nvme/vllm/vllm"
print("Container vllm pkg:", pkg_dir)
# Preserve compiled .so files from the preinstalled package inside the source tree so editable import works
so_count = 0
for root, _, files in os.walk(pkg_dir):
    rel = os.path.relpath(root, pkg_dir)
    for f in files:
        if f.endswith(".so"):
            dst_dir = os.path.join(src_pkg, rel)
            os.makedirs(dst_dir, exist_ok=True)
            dst = os.path.join(dst_dir, f)
            if not os.path.exists(dst):
                shutil.copy2(os.path.join(root, f), dst)
                so_count += 1
print(f"Copied {so_count} precompiled .so files into {src_pkg}")
PY

# Install lightweight eval/lint deps if missing (never reinstall torch/vllm CUDA wheels)
if ! python3 -c "import lm_eval" >/dev/null 2>&1; then
  uv pip install --system --no-deps lm-eval 2>/dev/null || true
  uv pip install --system datasets sacrebleu rouge_score sqlitedict zstandard jsonlines word2number more-itertools dill pytablewriter peft evaluate accelerate 2>&1 | tail -n 5 || true
fi
if ! command -v ruff >/dev/null 2>&1; then
  uv pip install --system pre-commit ruff mypy 2>&1 | tail -n 5 || true
fi

echo "=== [4/6] Install/Verify Nsight Systems & Nsight Compute ==="
if ! command -v nsys >/dev/null 2>&1 || ! command -v ncu >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq || true
  apt-get install -y -qq --no-install-recommends nsight-systems-cli nsight-compute 2>&1 | tail -n 15 || \
    apt-get install -y -qq --no-install-recommends cuda-nsight-systems-13-0 cuda-nsight-compute-13-0 2>&1 | tail -n 15 || \
    apt-get install -y -qq --no-install-recommends cuda-nsight-systems-12-8 cuda-nsight-compute-12-8 2>&1 | tail -n 15 || true
fi
# Add NVIDIA nsight bin paths if installed under /opt/nvidia
for d in /opt/nvidia/nsight-systems/*/bin /opt/nvidia/nsight-compute/* /usr/local/cuda/bin; do
  [ -d "$d" ] && export PATH="$d:$PATH"
done
echo "nsys: $(command -v nsys || echo MISSING)"
echo "ncu:  $(command -v ncu || echo MISSING)"
if command -v ncu >/dev/null 2>&1; then
  ncu --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed \
    python3 -c "import torch; a=torch.randn(1024,1024,device='cuda',dtype=torch.bfloat16); b=a@a; torch.cuda.synchronize()" \
    >/tmp/ncu_smoke.log 2>&1 && echo "NCU hardware counters: OK" || echo "NCU hardware counters: BLOCKED ($(grep -iE 'ERR_|permission|denied|fail' /tmp/ncu_smoke.log | head -n 2))"
fi

echo "=== [5/6] Cache Inkling-2-Mini Weights on Local NVMe ==="
python3 - << 'PY'
import os, time
from huggingface_hub import snapshot_download
dst = "/mnt/nvme/hf/Inkling-2-Mini"
t0 = time.time()
snapshot_download(
    repo_id="thinkingmachines/Inkling-2-Mini",
    local_dir=dst,
    max_workers=8,
)
gb = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(dst) for f in fs) / 1e9
print(f"Cached Inkling-2-Mini: {gb:.2f} GB in {time.time() - t0:.1f}s")
PY

echo "=== [6/6] Quick Inkling2 Import Check ==="
PYTHONPATH="$VLLM_DIR" python3 - << 'PY'
import vllm
from vllm.models.inkling2.quant_config import Inkling2QuantConfig
print("Imported vllm from:", vllm.__file__)
print("Inkling2 min capability:", Inkling2QuantConfig.get_min_capability())
PY
echo "PROVISION COMPLETE on $(hostname)"
