#!/usr/bin/env bash
#SBATCH --job-name=fastwam-walker
#SBATCH --partition=sla100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:1
#SBATCH --output=/data-sl/sl20230172/locoman/fastwam-runs/fastwam-%j.out
#SBATCH --error=/data-sl/sl20230172/locoman/fastwam-runs/fastwam-%j.err

set -euo pipefail

# Adjust these paths for the target cluster.
IMAGE="${IMAGE:-/data-sl/sl20230172/locoman/fastwam-walker-v0.3.sif}"
DATA="${DATA:-/data-sl/sl20230172/locoman/datasets/walker_teleop_wam}"
OUTPUT="${OUTPUT:-/data-sl/sl20230172/locoman/fastwam-runs}"
CACHE="${CACHE:-/data-sl/sl20230172/locoman/fastwam-text-cache}"

mkdir -p "${OUTPUT}" "${CACHE}"

export HYDRA_FULL_ERROR=1

srun --ntasks=1 \
  singularity exec --nv \
  --bind "${DATA}:/workspace/FastWAM/data/walker_teleop_wam" \
  --bind "${CACHE}:/workspace/FastWAM/data/text_embeds_cache" \
  --bind "${OUTPUT}:/workspace/FastWAM/runs" \
  "${IMAGE}" \
  bash /workspace/FastWAM/scripts/docker/train_walker.sh 1 \
  batch_size=1 \
  gradient_accumulation_steps=1 \
  num_epochs=1 \
  hydra/job_logging=disabled
