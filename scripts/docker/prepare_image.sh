#!/usr/bin/env bash
# Prepare everything needed to build the fastwam-walker docker image.
#
# It will:
#   1. download Wan2.2 pretrained weights (if ./checkpoints is incomplete)
#   2. preprocess the ActionDiT walker backbone (action_dim=48)
#   3. symlink/copy the walker dataset into ./data/walker_teleop_wam
#   4. print the docker build command
#
# Usage:
#   bash scripts/docker/prepare_image.sh [dataset_src]
#     dataset_src defaults to /data/wam_data/lerobot/walker_teleop_wam
set -euo pipefail

cd "$(dirname "$0")/../.."   # repo root

DATASET_SRC="${1:-/data/wam_data/lerobot/walker_teleop_wam}"
BACKBONE="checkpoints/ActionDiT_walker_alphascale_1024hdim.pt"

# ---- 1) pretrained weights ----
if [[ ! -e checkpoints/Wan-AI/Wan2.2-TI2V-5B/diffusion_pytorch_model-00001-of-00004.safetensors ]]; then
  echo "==> downloading Wan2.2 pretrained weights..."
  bash scripts/download_models.sh ./checkpoints
else
  echo "==> Wan2.2 weights already present, skip download"
fi

# ---- 2) ActionDiT walker backbone ----
if [[ ! -e "${BACKBONE}" ]]; then
  echo "==> preprocessing ActionDiT walker backbone (action_dim=48)..."
  python scripts/preprocess_action_dit_backbone.py \
    --model-config configs/model/fastwam_walker.yaml \
    --output "${BACKBONE}" \
    --device cuda \
    --dtype bfloat16
else
  echo "==> backbone already present: ${BACKBONE}"
fi

# ---- 3) dataset ----
mkdir -p data
if [[ ! -e data/walker_teleop_wam ]]; then
  echo "==> linking dataset ${DATASET_SRC} -> data/walker_teleop_wam"
  ln -s "$(readlink -f "${DATASET_SRC}")" data/walker_teleop_wam
else
  echo "==> dataset link already present: data/walker_teleop_wam"
fi

echo
echo "All set. Build the image with:"
echo "  cd $(pwd) && docker build -t fastwam-walker:latest ."
echo
echo "NOTE: if data/walker_teleop_wam is a symlink, docker COPY will follow it;"
echo "make sure the dataset is readable from the docker build context, or copy it manually:"
echo "  cp -rL ${DATASET_SRC} ./data/walker_teleop_wam"
