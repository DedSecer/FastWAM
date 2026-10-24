#!/usr/bin/env bash
# Download all pretrained weights required for FastWAM walker training.
#
# Layout produced (under ${DIFFSYNTH_MODEL_BASE_PATH:-./checkpoints}):
#   Wan-AI/Wan2.2-TI2V-5B/diffusion_pytorch_model-*.safetensors (+ index.json, config.json)
#   Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth                       (auto-redirect -> DiffSynth-Studio safetensors)
#   Wan-AI/Wan2.2-TI2V-5B/models_t5_umt5-xxl-enc-bf16.pth      (auto-redirect -> DiffSynth-Studio safetensors)
#   Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/*                   (tokenizer)
#
# NOTE: this task uses load_text_encoder=false + cached T5 embeds, but the T5
# encoder/tokenizer weights are still needed to run scripts/precompute_text_embeds.py.
#
# Usage:
#   bash scripts/download_models.sh [output_dir]
#   DIFFSYNTH_DOWNLOAD_SOURCE=huggingface bash scripts/download_models.sh   # default: modelscope
set -euo pipefail

OUT_DIR="${1:-./checkpoints}"
export DIFFSYNTH_MODEL_BASE_PATH="${OUT_DIR}"
mkdir -p "${OUT_DIR}"

# The loader redirects T5 / VAE to DiffSynth-Studio converted safetensors, so
# we download the redirected files directly to the expected local paths.
TI2V5B_DIR="${OUT_DIR}/Wan-AI/Wan2.2-TI2V-5B"
T2V13B_DIR="${OUT_DIR}/Wan-AI/Wan2.1-T2V-1.3B"
DIFFSYNTH_DIR="${OUT_DIR}/DiffSynth-Studio/Wan-Series-Converted-Safetensors"
mkdir -p "${TI2V5B_DIR}" "${T2V13B_DIR}" "${DIFFSYNTH_DIR}"

SOURCE="${DIFFSYNTH_DOWNLOAD_SOURCE:-modelscope}"

if [[ "${SOURCE}" == "huggingface" ]]; then
  echo "[download] source=huggingface"
  PY_DOWNLOAD() { python "$@"; }
  TI2V5B_REPO="Wan-AI/Wan2.2-TI2V-5B"
  T2V13B_REPO="Wan-AI/Wan2.1-T2V-1.3B"
  DIFFSYNTH_REPO="DiffSynth-Studio/Wan-Series-Converted-Safetensors"
else
  echo "[download] source=modelscope"
  TI2V5B_REPO="Wan-AI/Wan2.2-TI2V-5B"
  T2V13B_REPO="Wan-AI/Wan2.1-T2V-1.3B"
  DIFFSYNTH_REPO="DiffSynth-Studio/Wan-Series-Converted-Safetensors"
fi

echo "==> [1/3] Wan2.2-TI2V-5B DiT weights -> ${TI2V5B_DIR}"
python - <<PY
from modelscope import snapshot_download
snapshot_download(
    "${TI2V5B_REPO}",
    local_dir="${TI2V5B_DIR}",
    allow_file_pattern=["diffusion_pytorch_model*.safetensors", "diffusion_pytorch_model*.json", "configuration.json"],
    local_files_only=False,
)
PY

echo "==> [2/3] Wan2.2 VAE + T5 encoder (DiffSynth converted) -> ${DIFFSYNTH_DIR}"
python - <<PY
from modelscope import snapshot_download
snapshot_download(
    "${DIFFSYNTH_REPO}",
    local_dir="${DIFFSYNTH_DIR}",
    allow_file_pattern=["Wan2.2_VAE.safetensors", "models_t5_umt5-xxl-enc-bf16.safetensors"],
    local_files_only=False,
)
PY

echo "==> [3/3] umt5-xxl tokenizer (Wan2.1-T2V-1.3B/google/umt5-xxl) -> ${T2V13B_DIR}"
python - <<PY
from modelscope import snapshot_download
snapshot_download(
    "${T2V13B_REPO}",
    local_dir="${T2V13B_DIR}",
    allow_file_pattern=["google/umt5-xxl/*"],
    local_files_only=False,
)
PY

echo
echo "==> Downloaded. Directory tree:"
find "${OUT_DIR}" -maxdepth 4 -type f | sort
echo
echo "Next steps:"
echo "  export DIFFSYNTH_MODEL_BASE_PATH=$(cd "${OUT_DIR}" && pwd)"
echo "  python scripts/preprocess_action_dit_backbone.py \\"
echo "    --model-config configs/model/fastwam_walker.yaml \\"
echo "    --output ${OUT_DIR}/ActionDiT_walker_alphascale_1024hdim.pt \\"
echo "    --device cuda --dtype bfloat16"
