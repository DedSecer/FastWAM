# FastWAM Walker 训练镜像使用说明

本镜像将 **代码 + 配置 + 预训练权重** 打包；walker 数据集在运行时从宿主机挂载，避免重复保存数据并支持独立更新。

## 镜像内容

| 内容 | 路径（镜像内） | 说明 |
|---|---|---|
| FastWAM 代码 | `/workspace/FastWAM` | pip -e 安装 |
| walker 配置 | `configs/{data,task,model}/*walker*` | action 48 维 / state 65 维 / 单相机 head |
| Wan2.2-TI2V-5B 权重 | `/workspace/FastWAM/checkpoints` | DiT + VAE + T5 + tokenizer |
| ActionDiT backbone | `checkpoints/ActionDiT_walker_alphascale_1024hdim.pt` | 为 48 维动作重新插值 |
| walker 数据集 | `/workspace/FastWAM/data/walker_teleop_wam` | 运行时从宿主机挂载的 LeRobot v3.0 数据集 |

## 一、本地构建（只需要权重和代码）

数据集不参与 Docker 构建，由运行时挂载。准备权重和 ActionDiT backbone，然后构建镜像：

```bash
cd /data/Repo/FastWAM

# 下载权重并准备 ActionDiT backbone（已存在的文件会自动跳过）
bash scripts/docker/prepare_image.sh

# 构建镜像（主要体积来自权重）
docker build -t fastwam-walker:latest .
```

## 二、导出 & 上传到远程服务器

```bash
# 导出（压缩后约 20GB+）
docker save fastwam-walker:latest | gzip > fastwam-walker.tar.gz

# 传输（rsync 支持断点续传，推荐）
rsync -avP fastwam-walker.tar.gz user@remote-server:/data/images/

# 远程加载
ssh user@remote-server
docker load < /data/images/fastwam-walker.tar.gz
```

也可推到镜像仓库：

```bash
docker tag fastwam-walker:latest <registry>/fastwam-walker:latest
docker push <registry>/fastwam-walker:latest
```

## 三、远程服务器训练

要求：NVIDIA 驱动 + `nvidia-container-toolkit`，**无需**宿主机装 CUDA/conda。数据集、文本缓存和训练输出都从宿主机挂载，镜像本身不包含数据集。

```bash
DATA=/data/wam_data/lerobot/walker_teleop_wam
CACHE=/data/wam_data/text_embeds_cache
OUTPUT=/data/train_outputs
mkdir -p "${CACHE}" "${OUTPUT}"

# 8 卡
docker run --gpus all --shm-size=64g --name fastwam_train \
  -v "${DATA}:/workspace/FastWAM/data/walker_teleop_wam" \
  -v "${CACHE}:/workspace/FastWAM/data/text_embeds_cache" \
  -v "${OUTPUT}:/workspace/FastWAM/runs" \
  fastwam-walker:latest 8

# 单卡（建议使用大显存 GPU；24GB Quadro RTX 6000 在 ZeRO-1 优化器初始化时已出现 OOM，减小 batch 或增加梯度累积不能解决该阶段的显存不足）
docker run --gpus all --shm-size=32g \
  -v "${DATA}:/workspace/FastWAM/data/walker_teleop_wam" \
  -v "${CACHE}:/workspace/FastWAM/data/text_embeds_cache" \
  -v "${OUTPUT}:/workspace/FastWAM/runs" \
  fastwam-walker:latest 1 \
  batch_size=2 gradient_accumulation_steps=8
```

说明：
- `DATA` 必须直接包含 `meta/`、`data/` 和 `videos/`，并且当前用户可写，因为入口会生成 `meta/tasks.jsonl`。
- 入口脚本自动执行：① 预计算 T5 文本缓存（只有 1 条指令，秒级）→ ② `bash scripts/train_zero1.sh <gpus> task=walker_uncond_1cam224_1e-4`。
- `CACHE` 保存 T5 文本 embedding，入口会在其中使用 `walker/` 子目录；`OUTPUT` 保存 checkpoint、日志和归一化统计文件。
- 额外的 hydra override 直接跟在 GPU 数后面（如上例 `batch_size=2`）。
- 首次训练 `pretrained_norm_stats: null`，训练开始时会自动统计并保存 `runs/.../dataset_stats.json`；后续复训可加：
  `data.train.pretrained_norm_stats=/workspace/FastWAM/runs/<task>/<run_id>/dataset_stats.json`
- 预计算和训练入口均使用 `hydra/job_logging=disabled`，避免在只读镜像根目录创建 `precompute_text_embeds.log` 或 `train.log`；入口日志仍保存在 `runs/logs/`。Slurm 脚本也显式传入该选项，因此已包含预计算修复的旧 SIF 无需重建即可应用训练日志修复。

## 四、Slurm + Singularity 训练

仓库提供了 [scripts/slurm/fastwam.sh](../slurm/fastwam.sh)，用于在 Slurm 集群中启动 SIF 镜像。它使用 `srun` 启动单个训练 task，并通过 `--nv` 暴露 GPU；数据集、文本 embedding 缓存、日志和 checkpoint 都绑定到宿主机的可写目录，不向只读 SIF 内部写入文件。

脚本默认使用以下路径，提交前可直接修改脚本顶部，或通过环境变量覆盖：

```bash
IMAGE=/data-sl/sl20230172/locoman/fastwam-walker-v0.1.sif
DATA=/data-sl/sl20230172/locoman/datasets/walker_teleop_wam
OUTPUT=/data-sl/sl20230172/locoman/fastwam-runs
CACHE=/data-sl/sl20230172/locoman/fastwam-text-cache
```

首次使用前，确保 Slurm 输出目录已经存在，因为 `#SBATCH --output` 和 `#SBATCH --error` 会在脚本执行前打开文件：

```bash
mkdir -p /data-sl/sl20230172/locoman/fastwam-runs
```

确认 `DATA` 是直接包含 `meta/`、`data/` 和 `videos/` 的数据集根目录，并且当前用户可写：

```bash
DATA=/data-sl/sl20230172/locoman/datasets/walker_teleop_wam
ls -l "${DATA}/meta/tasks.parquet"
touch "${DATA}/meta/write_test" && rm "${DATA}/meta/write_test"
```

提交单卡测试任务：

```bash
sbatch --chdir=/data-sl/sl20230172/locoman scripts/slurm/fastwam.sh
```

也可以不修改脚本，使用环境变量覆盖路径：

```bash
IMAGE=/data-sl/sl20230172/locoman/fastwam-walker-v0.1.sif \
DATA=/data-sl/sl20230172/locoman/datasets/walker_teleop_wam \
OUTPUT=/data-sl/sl20230172/locoman/fastwam-runs \
CACHE=/data-sl/sl20230172/locoman/fastwam-text-cache \
sbatch --chdir=/data-sl/sl20230172/locoman scripts/slurm/fastwam.sh
```

`batch_size=1`、`gradient_accumulation_steps=1` 和 `num_epochs=1` 只是镜像连通性测试参数。正式训练前应根据 GPU 显存和训练计划调整；单卡脚本中的 `1` 表示使用一个训练进程，不等于 CPU 数量。

## 五、断点续训

```bash
docker run --gpus all --shm-size=64g \
  -v "${DATA}:/workspace/FastWAM/data/walker_teleop_wam" \
  -v "${CACHE}:/workspace/FastWAM/data/text_embeds_cache" \
  -v "${OUTPUT}:/workspace/FastWAM/runs" \
  fastwam-walker:latest 8 \
  resume=/workspace/FastWAM/runs/walker_uncond_1cam224_1e-4/<run_id>/checkpoint/<step>
```

## 六、常用 hydra overrides

| 参数 | 作用 |
|---|---|
| `batch_size=N` | 每卡 batch |
| `num_epochs=N` | epoch 数（walker 数据集小，默认 20） |
| `model.compile_training_denoise=true` | 编译降噪核，提速约 10% |
| `model.mot_checkpoint_mixed_attn` | 当前 MoT 实现不支持开启，保持默认 `false` |
| `learning_rate=X` | 学习率 |
| `wandb.enabled=true` `wandb.mode=online` | 开启 wandb 记录 |
