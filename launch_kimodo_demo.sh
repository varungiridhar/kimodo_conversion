#!/bin/bash
set -euo pipefail

REPO_DIR="/storage/home/hcoda1/6/vgiridhar6/forks/humanoid/external/kimodo"
ENV_PATH="/storage/project/r-agarg35-0/vgiridhar6/.conda/envs/kimodo"

export HF_HUB_CACHE="${REPO_DIR}/large/hf_cache/hub"
export TRANSFORMERS_CACHE="${HF_HUB_CACHE}"
export SERVER_NAME="0.0.0.0"
export SERVER_PORT="${SERVER_PORT:-7860}"
mkdir -p "${HF_HUB_CACHE}"
if [[ -f "${HOME}/.cache/huggingface/token" ]]; then
  export HF_TOKEN="$(cat "${HOME}/.cache/huggingface/token")"
fi

source /usr/local/pace-apps/manual/packages/anaconda3/2022.05.0.1/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"

echo "=== Kimodo demo launch ==="
echo "Node: $(hostname)"
echo "Python: $(which python)"
nvidia-smi -L || true
echo "HF_HUB_CACHE=${HF_HUB_CACHE}"
echo "HF_TOKEN set: ${HF_TOKEN:+yes}"
echo "Server: ${SERVER_NAME}:${SERVER_PORT}"
echo "Model: Kimodo-SOMA-RP-v1.1 (full 700h Bones Rigplay 1)"
echo "=========================="

cd "${REPO_DIR}"
exec kimodo_demo --model Kimodo-SMPLX-RP-v1
