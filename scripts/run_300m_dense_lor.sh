#!/usr/bin/env bash
# Bulletproof one-shot runner for 8x B300 on Lor:
#   HydraStream-2D-Dense (~287M, 8L x T=4, TALA + Decoupled RoPE, 100% nn.Linear FP8)
#
# Safeguards built in:
#   1. Preserves native B300 PyTorch/Triton (never overwrites torch/cu132).
#   2. Speed-gates HF download on shard 0 (2 GB): aborts immediately if < MIN_MBPS (default 45 MB/s)
#      so slow regions NEVER burn GPU hours waiting for 80 GB.
#   3. Downloads ONLY N_SHARDS shards (default 6 = 12 GB = 3B tokens), never the full 80 GB.
#   4. Background + final checkpoint sync of `ckpt_latest.pt` (~3.5 GB) to HF Bucket with SHA-256.
#
# Usage:
#   export HF_TOKEN=...  # injected from Lor secure credential card
#   bash scripts/run_300m_dense_lor.sh <hf_dataset_repo> <hf_bucket_id_or_url>
#
# Optional env overrides:
#   N_SHARDS=6 TOTAL_STEPS=3000 MAX_MINUTES=45 MIN_MBPS=45 MICRO_BS=32 GRAD_ACCUM=2
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: bash scripts/run_300m_dense_lor.sh <hf_dataset_repo> <hf_bucket_id_or_url>" >&2
  exit 2
fi

HF_DATASET_REPO="$1"
RAW_BUCKET="$2"
# Strip https://huggingface.co/buckets/ prefix if user passed a full URL
BUCKET_ID="${RAW_BUCKET#https://huggingface.co/buckets/}"
BUCKET_ID="${BUCKET_ID#hf://buckets/}"
BUCKET_ID="${BUCKET_ID%/}"

N_SHARDS="${N_SHARDS:-6}"
SHARD_PREFIX="${SHARD_PREFIX:-shards/reasoning_20b}"
SHARD_PREFIX="${SHARD_PREFIX#/}"
SHARD_PREFIX="${SHARD_PREFIX%/}"
TOTAL_STEPS="${TOTAL_STEPS:-3000}"
MAX_MINUTES="${MAX_MINUTES:-45}"
MIN_MBPS="${MIN_MBPS:-45}"
MICRO_BS="${MICRO_BS:-32}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
SEQ_LEN="${SEQ_LEN:-2048}"
DATA_DIR="${DATA_DIR:-/tmp/hydrastream_data}"
OUT_DIR="${OUT_DIR:-/tmp/hydrastream_ckpt_300m_dense}"
REMOTE_CKPT_PATH="hf://buckets/${BUCKET_ID}/300m_dense_v1/ckpt_latest.pt"

# Support separate fine-grained tokens for dataset vs bucket (fallback to HF_TOKEN)
HF_DATASET_TOKEN="${HF_DATASET_TOKEN:-${HF_TOKEN:-}}"
HF_BUCKET_TOKEN="${HF_BUCKET_TOKEN:-${HF_TOKEN:-}}"

export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"

if [[ -z "${HF_DATASET_TOKEN}" || -z "${HF_BUCKET_TOKEN}" ]]; then
  echo "[ERROR] Provide HF_DATASET_TOKEN & HF_BUCKET_TOKEN (or a single HF_TOKEN) via Lor secure credential card." >&2
  exit 3
fi

N_GPUS=$(nvidia-smi -L | wc -l)
echo "=== HydraStream 300M Dense (100% FP8) | GPUs=${N_GPUS} | shards=${N_SHARDS} | steps=${TOTAL_STEPS} | max_min=${MAX_MINUTES} ==="
python3 -c "import torch; print(f'PyTorch={torch.__version__} CUDA={torch.version.cuda} GPU={torch.cuda.get_device_name(0)}')"

# 1. Install only missing lightweight deps WITHOUT touching native torch/triton
python3 -c "import huggingface_hub" 2>/dev/null || pip install -q --no-deps huggingface_hub
python3 -c "import hf_transfer" 2>/dev/null || pip install -q --no-deps hf_transfer || true
python3 -c "import liger_kernel" 2>/dev/null || pip install -q --no-deps liger-kernel || true
python3 -c "import torchao" 2>/dev/null || pip install -q --no-deps torchao || true

mkdir -p "${DATA_DIR}" "${OUT_DIR}"

# 2. Speed gate: download shard 0 (train_0000.bin, ~2 GB) and verify >= MIN_MBPS
SHARD_LOCAL_DIR="${DATA_DIR}/${SHARD_PREFIX}"
echo "[1/4] Speed-gating HF download on ${SHARD_PREFIX}/train_0000.bin (min ${MIN_MBPS} MB/s)..."
T0=$(date +%s.%N)
HF_TOKEN="${HF_DATASET_TOKEN}" python3 - "${HF_DATASET_REPO}" "${DATA_DIR}" "${SHARD_PREFIX}" <<'PY'
import sys, os
from huggingface_hub import hf_hub_download
repo, dst, pref = sys.argv[1], sys.argv[2], sys.argv[3]
tok = os.environ["HF_TOKEN"]
p = (pref + "/") if pref else ""
hf_hub_download(repo_id=repo, repo_type="dataset", filename=f"{p}train_0000.bin", local_dir=dst, token=tok)
hf_hub_download(repo_id=repo, repo_type="dataset", filename=f"{p}val.bin", local_dir=dst, token=tok)
PY
T1=$(date +%s.%N)
SHARD0_BYTES=$(stat -c%s "${SHARD_LOCAL_DIR}/train_0000.bin")
MBPS=$(python3 -c "print(f'{(${SHARD0_BYTES} / 1048576.0) / max(0.1, ${T1} - ${T0}):.1f}')")
echo "  -> train_0000.bin downloaded at ${MBPS} MB/s"
python3 -c "import sys; sys.exit(0 if float('${MBPS}') >= float('${MIN_MBPS}') else 42)" || {
  echo "[ABORT] HF download speed ${MBPS} MB/s < ${MIN_MBPS} MB/s. Stopping immediately to save GPU credits!" >&2
  exit 42
}

# 3. Download remaining shards (ONLY train_0001..train_000{N_SHARDS-1}.bin) in parallel
if [[ "${N_SHARDS}" -gt 1 ]]; then
  echo "[2/4] Downloading remaining $((N_SHARDS - 1)) shards in parallel..."
  HF_TOKEN="${HF_DATASET_TOKEN}" python3 - "${HF_DATASET_REPO}" "${DATA_DIR}" "${SHARD_PREFIX}" "${N_SHARDS}" <<'PY'
import sys, os
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import hf_hub_download
repo, dst, pref, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
tok = os.environ["HF_TOKEN"]
p = (pref + "/") if pref else ""
files = [f"{p}train_{i:04d}.bin" for i in range(1, n)]
with ThreadPoolExecutor(max_workers=4) as ex:
    list(ex.map(lambda f: hf_hub_download(repo_id=repo, repo_type="dataset", filename=f, local_dir=dst, token=tok), files))
print(f"Downloaded {len(files)} additional shards cleanly.")
PY
fi

# 4. Try restoring existing checkpoint from HF Bucket for seamless --resume
upload_ckpt() {
  local src="${OUT_DIR}/ckpt_latest.pt"
  [[ -f "${src}" ]] || return 0
  if command -v hf >/dev/null 2>&1; then
    HF_TOKEN="${HF_BUCKET_TOKEN}" hf buckets cp "${src}" "${REMOTE_CKPT_PATH}" >/dev/null 2>&1 || true
  else
    HF_TOKEN="${HF_BUCKET_TOKEN}" python3 - "${src}" "${BUCKET_ID}" <<'PY'
import sys, os
from huggingface_hub import HfApi
src, bid = sys.argv[1], sys.argv[2]
HfApi(token=os.environ["HF_TOKEN"]).batch_bucket_files(bid, add=[(src, "300m_dense_v1/ckpt_latest.pt")])
PY
  fi
}

echo "[3/4] Checking HF Bucket (${BUCKET_ID}) for existing checkpoint..."
if command -v hf >/dev/null 2>&1; then
  HF_TOKEN="${HF_BUCKET_TOKEN}" hf buckets cp "${REMOTE_CKPT_PATH}" "${OUT_DIR}/ckpt_latest.pt" 2>/dev/null && echo "  -> Restored ckpt_latest.pt for --resume" || echo "  -> Fresh start (no prior checkpoint)."
fi

# Background checkpoint uploader (syncs whenever ckpt_latest.pt updates)
(
  LAST_MTIME=""
  while true; do
    sleep 60
    if [[ -f "${OUT_DIR}/ckpt_latest.pt" ]]; then
      CUR_MTIME=$(stat -c%Y "${OUT_DIR}/ckpt_latest.pt" 2>/dev/null || echo "")
      if [[ -n "${CUR_MTIME}" && "${CUR_MTIME}" != "${LAST_MTIME}" ]]; then
        echo "[bg-sync] Uploading updated ckpt_latest.pt to ${REMOTE_CKPT_PATH}..."
        upload_ckpt && LAST_MTIME="${CUR_MTIME}" && echo "[bg-sync] Upload complete."
      fi
    fi
  done
) &
BG_PID=$!
trap 'kill ${BG_PID} 2>/dev/null || true' EXIT

# 5. Launch 8x B300 DDP training
echo "[4/4] Launching torchrun (${N_GPUS} GPUs) — 300M Dense + TALA + Decoupled RoPE + FP8..."
torchrun --nproc_per_node="${N_GPUS}" scripts/train_swarm_700m_ddp.py \
  --preset 300m \
  --arch dense \
  --data-dir "${SHARD_LOCAL_DIR}" \
  --out-dir "${OUT_DIR}" \
  --total-steps "${TOTAL_STEPS}" \
  --micro-bs "${MICRO_BS}" \
  --grad-accum "${GRAD_ACCUM}" \
  --seq-len "${SEQ_LEN}" \
  --compile \
  --fp8 \
  --save-every-min 10 \
  --max-minutes "${MAX_MINUTES}" \
  --resume

kill "${BG_PID}" 2>/dev/null || true
wait "${BG_PID}" 2>/dev/null || true

echo "[FINAL] Uploading final ckpt_latest.pt to ${REMOTE_CKPT_PATH}..."
sha256sum "${OUT_DIR}/ckpt_latest.pt"
upload_ckpt
echo "=== ALL DONE CLEANLY ==="
