# FastWAM walker training image
# Code + configs + pretrained weights are baked into the image. The walker
# dataset is mounted at runtime so it can remain outside the image.
#
# Build (repo root):
#   docker build -t fastwam-walker:latest .
#
# IMPORTANT: place these under repo root before building (prepare_image.sh does it):
#   ./checkpoints/     Wan2.2-TI2V-5B weights + ActionDiT backbone .pt
FROM nvcr.io/nvidia/pytorch:24.05-py3

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Asia/Shanghai

# ---- system deps (git needed by pip, ffmpeg by av/pyav decode) ----
RUN apt-get update && apt-get install -y --no-install-recommends \
        git ffmpeg libgl1 libglib2.0-0 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/FastWAM

# ---- python deps (torch/torchvision already in base image are cu124;
#      we reinstall exact pinned versions with cu128 per pyproject) ----
COPY pyproject.toml ./
RUN pip install --no-cache-dir -U pip && \
    pip install --no-cache-dir torch==2.7.1+cu128 torchvision==0.22.1+cu128 \
        --extra-index-url https://download.pytorch.org/whl/cu128

# ---- install fastwam (source layer changes less often than weights) ----
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts
COPY experiments ./experiments
COPY third_party ./third_party
COPY README.md LICENSE ./
RUN pip install --no-cache-dir -e . --no-deps && \
    pip install --no-cache-dir -e .

# ---- weights (largest layer, keep near the end) ----
COPY checkpoints ./checkpoints

# Runtime-mounted directories. The dataset and cache are supplied by the host.
RUN mkdir -p data/text_embeds_cache data/walker_teleop_wam

ENV DIFFSYNTH_MODEL_BASE_PATH=/workspace/FastWAM/checkpoints
ENV PYTHONUNBUFFERED=1

# ---- sanity check at build time: model components + weights readable ----
RUN python -c "import fastwam, torch, pyarrow, av, numpy, cv2; print('fastwam ok, torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'numpy', numpy.__version__, 'opencv', cv2.__version__)" && \
    python -c "import glob; assert len(glob.glob('checkpoints/Wan-AI/Wan2.2-TI2V-5B/diffusion_pytorch_model*.safetensors')) > 0, 'missing Wan2.2 DiT weights'; print('weights ok')"

# entrypoint: ./scripts/docker/train_walker.sh <num_gpus> [extra hydra overrides...]
COPY scripts/docker/train_walker.sh ./scripts/docker/train_walker.sh
RUN chmod +x scripts/docker/train_walker.sh scripts/download_models.sh

ENTRYPOINT ["./scripts/docker/train_walker.sh"]
CMD ["1"]
