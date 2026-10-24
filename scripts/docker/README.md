# FastWAM Walker 训练镜像使用说明

本镜像将 **代码 + 配置 + 预训练权重 + walker 数据集** 全部打包，远程服务器上只需 `docker run` 即可开始训练，无需联网下载任何东西。

## 镜像内容

| 内容 | 路径（镜像内） | 说明 |
|---|---|---|
| FastWAM 代码 | `/workspace/FastWAM` | pip -e 安装 |
| walker 配置 | `configs/{data,task,model}/*walker*` | action 48 维 / state 65 维 / 单相机 head |
| Wan2.2-TI2V-5B 权重 | `/workspace/FastWAM/checkpoints` | DiT + VAE + T5 + tokenizer |
| ActionDiT backbone | `checkpoints/ActionDiT_walker_alphascale_1024hdim.pt` | 为 48 维动作重新插值 |
| walker 数据集 | `/workspace/FastWAM/data/walker_teleop_wam` | LeRobot v3.0，100 episodes |

## 一、本地构建（在有权重和数据集的机器上）

```bash
cd /data/Repo/FastWAM

# 一键准备权重 + backbone + 数据集软链（若已下载会自动跳过）
bash scripts/docker/prepare_image.sh /data/wam_data/lerobot/walker_teleop_wam

# 若 data/walker_teleop_wam 是软链，docker COPY 会跟随软链复制内容，一般没问题；
# 如遇构建上下文问题可改为实体拷贝：
#   rm data/walker_teleop_wam && cp -rL /data/wam_data/lerobot/walker_teleop_wam ./data/walker_teleop_wam

# 构建镜像（约 30~40GB，主要来自权重）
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

要求：NVIDIA 驱动 + `nvidia-container-toolkit`，**无需**宿主机装 CUDA/conda。

```bash
# 8 卡
docker run --gpus all --shm-size=64g --name fastwam_train \
  -v /data/train_outputs:/workspace/FastWAM/runs \
  fastwam-walker:latest 8

# 单卡（约需 >=48GB 显存；24GB 的 Quadro RTX 6000 跑不动，batch 需大幅调小并开梯度累积）
docker run --gpus all --shm-size=32g \
  -v /data/train_outputs:/workspace/FastWAM/runs \
  fastwam-walker:latest 1 \
  batch_size=2 gradient_accumulation_steps=8 model.mot_checkpoint_mixed_attn=true
```

说明：
- 入口脚本自动执行：① 预计算 T5 文本缓存（只有 1 条指令，秒级）→ ② `bash scripts/train_zero1.sh <gpus> task=walker_uncond_1cam224_1e-4`。
- `-v ...:/workspace/FastWAM/runs` 把 checkpoint/日志挂到宿主机，容器删除后训练产物不丢。
- 额外的 hydra override 直接跟在 GPU 数后面（如上例 `batch_size=2`）。
- 首次训练 `pretrained_norm_stats: null`，训练开始时会自动统计并保存 `runs/.../dataset_stats.json`；后续复训可加：
  `data.train.pretrained_norm_stats=/workspace/FastWAM/runs/<task>/<run_id>/dataset_stats.json`

## 四、断点续训

```bash
docker run --gpus all --shm-size=64g \
  -v /data/train_outputs:/workspace/FastWAM/runs \
  fastwam-walker:latest 8 \
  resume=/workspace/FastWAM/runs/walker_uncond_1cam224_1e-4/<run_id>/checkpoint/<step>
```

## 五、常用 hydra overrides

| 参数 | 作用 |
|---|---|
| `batch_size=N` | 每卡 batch |
| `num_epochs=N` | epoch 数（walker 数据集小，默认 20） |
| `model.compile_training_denoise=true` | 编译降噪核，提速约 10% |
| `model.mot_checkpoint_mixed_attn=true` | 激活 gradient checkpointing，省显存 |
| `learning_rate=X` | 学习率 |
| `wandb.enabled=true` `wandb.mode=online` | 开启 wandb 记录 |
