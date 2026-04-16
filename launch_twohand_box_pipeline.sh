#!/bin/bash
set -euo pipefail

REPO_DIR="/storage/home/hcoda1/6/vgiridhar6/forks/humanoid/external/kimodo"
ENV_PATH="/storage/project/r-agarg35-0/vgiridhar6/.conda/envs/kimodo"
JOB_DIR="${REPO_DIR}/large/twohand_box"
PROMPT="a person walks forward, bends down, grabs a large box with both hands together, and lifts it up with both arms"

export HF_HUB_CACHE="${REPO_DIR}/large/hf_cache/hub"
export TRANSFORMERS_CACHE="${HF_HUB_CACHE}"
export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0
if [[ -f "${HOME}/.cache/huggingface/token" ]]; then
  export HF_TOKEN="$(cat "${HOME}/.cache/huggingface/token")"
fi

source /usr/local/pace-apps/manual/packages/anaconda3/2022.05.0.1/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"

echo "=== Two-handed box pickup pipeline (SMPLX model) ==="
echo "Node: $(hostname)"
nvidia-smi -L || true
echo "Prompt: ${PROMPT}"
echo "Output: ${JOB_DIR}"
echo "====================================================="

cd "${REPO_DIR}"
mkdir -p "${JOB_DIR}"

echo ""
echo ">>> Step 1/3: text-to-motion (reference)"
kimodo_gen "${PROMPT}" \
  --model Kimodo-SMPLX-RP-v1 \
  --duration 5.0 \
  --seed 42 \
  --output "${JOB_DIR}/reference"

echo ""
echo ">>> Step 2/3: extract 3 keyframes"
python "${REPO_DIR}/scripts/extract_keyframes.py" \
  --input_npz "${JOB_DIR}/reference.npz" \
  --output_dir "${JOB_DIR}" \
  --skeleton smplx22 \
  --text "${PROMPT}" \
  --duration 5.0 \
  --seed 43

echo ""
echo ">>> Step 3/3: betweening with 3 keyframes"
kimodo_gen \
  --model Kimodo-SMPLX-RP-v1 \
  --input_folder "${JOB_DIR}" \
  --output "${JOB_DIR}/final"

echo ""
echo "Done. Outputs in ${JOB_DIR}:"
ls -la "${JOB_DIR}"
