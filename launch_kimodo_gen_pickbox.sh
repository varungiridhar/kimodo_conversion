#!/bin/bash
set -euo pipefail

REPO_DIR="/storage/home/hcoda1/6/vgiridhar6/forks/humanoid/external/kimodo"
ENV_PATH="/storage/project/r-agarg35-0/vgiridhar6/.conda/envs/kimodo"
JOB_DIR="${REPO_DIR}/large/pickbox_3kf"

export HF_HUB_CACHE="${REPO_DIR}/large/hf_cache/hub"
export TRANSFORMERS_CACHE="${HF_HUB_CACHE}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
if [[ -f "${HOME}/.cache/huggingface/token" ]]; then
  export HF_TOKEN="$(cat "${HOME}/.cache/huggingface/token")"
fi

source /usr/local/pace-apps/manual/packages/anaconda3/2022.05.0.1/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"

echo "=== kimodo_gen betweening with 3 keyframes ==="
echo "Node: $(hostname)"
nvidia-smi -L || true
echo "Input folder: ${JOB_DIR}"
echo "Keyframes: 15, 82, 134 (standing, pickup, stand-back-up)"
echo "=============================================="

cd "${REPO_DIR}"
exec kimodo_gen \
  --model Kimodo-SOMA-RP-v1.1 \
  --input_folder "${JOB_DIR}" \
  --output "${JOB_DIR}/generated" \
  --no-postprocess \
  --bvh
