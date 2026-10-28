#!/usr/bin/env bash
# Training entrypoint inside the docker image.
#
# Designed for job schedulers where stdout is not visible: ALL output is
# tee'd into timestamped log files under /workspace/FastWAM/runs/logs/.
# Mount /workspace/FastWAM/runs to the host to read the logs afterwards.
#
# Usage (from host):
#   docker run --gpus all --shm-size=64g \
#     -v /path/on/server/outputs:/workspace/FastWAM/runs \
#     fastwam-walker:latest 8
#
# Optional extra args are passed to train_zero1.sh as hydra overrides, e.g.:
#   fastwam-walker:latest 8 model.compile_training_denoise=true
set -euo pipefail

NPROC="${1:-1}"
shift || true

export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-/workspace/FastWAM/checkpoints}"
export PYTHONUNBUFFERED=1

cd /workspace/FastWAM

# ---- tee everything (stdout+stderr) into a persistent log file ----
mkdir -p runs/logs
STAMP="$(date +%Y-%m-%d_%H-%M-%S)"
LOG_FILE="runs/logs/entry_${STAMP}.log"
exec > >(tee -a "${LOG_FILE}") 2> >(tee -a "${LOG_FILE}" >&2)

echo "[entrypoint] $(date '+%F %T') num_gpus=${NPROC}, extra overrides: $*"
echo "[entrypoint] log file: /workspace/FastWAM/${LOG_FILE}"
echo "[entrypoint] host: $(hostname), gpus: $(nvidia-smi -L 2>/dev/null | wc -l) visible"
nvidia-smi -L || true
df -h /workspace/FastWAM || true

bash scripts/docker/prepare_walker.sh "${NPROC}"

# Train (DeepSpeed ZeRO-1)
echo "[entrypoint] starting training..."
bash scripts/train_zero1.sh "${NPROC}" task=walker_uncond_1cam224_1e-4 hydra/job_logging=disabled "$@"
echo "[entrypoint] training finished at $(date '+%F %T')"
