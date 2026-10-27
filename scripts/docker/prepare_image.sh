#!/usr/bin/env bash
# Prepare everything needed to build the fastwam-walker docker image.
#
# It will:
#   1. download Wan2.2 pretrained weights (if ./checkpoints is incomplete)
#   2. preprocess the ActionDiT walker backbone (action_dim=48)
#   3. print the docker build command
#
# The walker dataset is mounted at runtime and is not copied into the image.
#
# Usage:
#   bash scripts/docker/prepare_image.sh
set -euo pipefail

cd "$(dirname "$0")/../.."   # repo root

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

echo
echo "All set. Build the image with:"
echo "  cd $(pwd) && docker build -t fastwam-walker:latest ."
echo
echo "The walker dataset is not included in the image. Mount it at runtime:"
echo "  -v /path/to/walker_teleop_wam:/workspace/FastWAM/data/walker_teleop_wam"
