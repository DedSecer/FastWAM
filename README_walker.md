# FastWAM Walker 远程策略推理与机器人端执行指南

本文档包含 FastWAM 在人形机器人（Walker）上的**服务端 GPU 远程推理**、**机器人板卡 ROS 2 桥接执行**以及**动作可视化与监控**的完整运行说明与安全操作规范。

---

## 目录

- [一、架构概述](#一架构概述)
- [二、GPU 服务端配置与运行](#二gpu-服务端配置与运行)
  - [1. 环境准备](#1-环境准备)
  - [2. 文本缓存预计算](#2-文本缓存预计算)
  - [3. 启动策略服务](#3-启动策略服务)
  - [4. 实时推理监控（可选）](#4-实时推理监控可选)
- [三、机器人板卡配置与执行](#三机器人板卡配置与执行)
  - [1. 板卡环境与依赖](#1-板卡环境与依赖)
  - [2. 第一步：Dry-run 空跑验证（安全测试）](#2-第一步dry-run-空跑验证安全测试)
  - [3. 第二步：现场挂绳保护与真机执行](#3-第二步现场挂绳保护与真机执行)
  - [4. ROS 2 话题与接口说明](#4-ros-2-话题与接口说明)
- [四、Walker 动作可视化与回放](#四walker-动作可视化与回放)
  - [1. 离线动作评测可视化 Web 界面](#1-离线动作评测可视化-web-界面)
- [五、故障行为、安全机制与验证边界](#五故障行为安全机制与验证边界)

---

## 一、架构概述

FastWAM Walker 部署采用两端解耦架构：
- **GPU 服务器（服务端）**：运行完整的 FastWAM 扩散模型（ActionDiT + VAE），负责重负载的模型加载与去噪推理。
- **机器人板卡（客户端）**：仅需轻量 Python 环境（NumPy、Pillow、PyYAML、WebSocket 及已有 ROS 2），**不需要**安装 PyTorch/CUDA 或包含大体积依赖。板卡采集头部相机 RGB 和完整 65 维机器人状态，通过 WebSocket 发送给服务端；服务端返回已反归一化的 48 维动作；板卡将其拆解为身体 36 维（mimic36）与双手各 6 维，发布至底层控制节点。

```text
[ 机器人板卡 (ROS 2) ]
   ├── 头部 RGB (224x224) ────┐
   └── 状态反馈 (state65) ───┤ WebSocket (fastwam.walker.v1)
                             │ ───────────────────────────────► [ GPU 服务端 ]
   ┌── 身体动作 (mimic36) ◄──┤                                     FastWAM 推理
   └── 双手指令 (6+6)   ◄───┘ ◄─────────────────────────────── (action48)
```

两端协议版本为 `fastwam.walker.v1`，启动时强制校验模型配置维度、动作频率及两端 `conversion.json` 的 SHA256 元数据哈希，防止配置不匹配导致误操作。

---

## 二、GPU 服务端配置与运行

### 1. 环境准备

服务端需要已安装 FastWAM 的 Python 环境，补充 `websockets>=14,<16`：

```bash
python -m pip install 'websockets>=14,<16'
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export DIFFSYNTH_MODEL_BASE_PATH="$PWD/checkpoints"
```

运行目录须包含匹配的模型配置、归一化统计文件和权重；VAE 权重从本地模型目录加载。服务端不加载训练数据集、不生成未来视频。

### 2. 文本缓存预计算

文本缓存按完整训练 prompt 的 SHA256 命名。已有训练文本缓存可直接复用；若缺失，需先单独生成，避免与策略同时占用显存：

```bash
TASK='pick up the apple from the drawer with right hand, then place it on the cabinet.'

# override_instruction 跳过 tasks.jsonl 扫描，适用于 LeRobot v3 格式
python scripts/precompute_text_embeds.py task=walker_uncond_1cam224_1e-4 \
  "+override_instruction='$TASK'"
```

> **提示**：也可以在启动策略服务时通过 `--load-text-encoder` 在线编码，但这需要本地 T5/tokenizer 模型并会额外占用显存。

### 3. 启动策略服务

使用入口脚本 [scripts/serve_walker_policy.py](scripts/serve_walker_policy.py)：

```bash
python scripts/serve_walker_policy.py \
  --run-dir /mnt/data/fastwam-runs/2026-10-28_15-14-44 \
  --checkpoint /mnt/data/fastwam-runs/2026-10-28_15-14-44/checkpoints/weights/step_010240.pt \
  --conversion-json data/walker_teleop_wam/meta/conversion.json \
  --model-base-path "$PWD/checkpoints" \
  --text-cache-dir "$PWD/data/text_embeds_cache/walker" \
  --denoise-steps 10 \
  --host 127.0.0.1 \
  --port 8848
```

主要参数说明：
- `--run-dir`：训练 run 目录，用于读取配置和 `dataset_stats.json`。
- `--checkpoint`：模型权重文件路径。若省略，会自动选择该 run 目录下数字 step 最大的权重。
- `--conversion-json`：关节与通道映射元数据，必须与机器人板卡端使用的完全一致。
- `--denoise-steps`：去噪步数（默认 10 步）。
- `--compile`：可选优化开关，开启后会编译去噪核心（首次调用会有编译开销，必须在接管前预热）。
- `--host`：默认仅监听 loopback (`127.0.0.1`)。机器人可通过 SSH 隧道访问；直连时显式设置为服务器内网 IP，并配置防火墙。

> **安全注意**：WebSocket 服务**未开启认证与 TLS**，只能在受信任的专用局域网或 SSH 隧道中使用，**切勿直接暴露在公网**。服务同时只允许一个活动控制会话。

### 4. 实时推理监控（可选）

启动服务端时加上 `--viewer` 即可在本地开启只读 Web 实时监控面板：

```bash
python scripts/serve_walker_policy.py \
  --run-dir /mnt/data/fastwam-runs/2026-10-28_15-14-44 \
  --checkpoint /mnt/data/fastwam-runs/2026-10-28_15-14-44/checkpoints/weights/step_010240.pt \
  --conversion-json data/walker_teleop_wam/meta/conversion.json \
  --viewer --viewer-port 8766
```

浏览器访问 `http://127.0.0.1:8766`，可实时查看端到端延迟、相机输入、动作序列队列及关节角度历史曲线。

---

## 三、机器人板卡配置与执行

### 1. 板卡环境与依赖

板卡只需在已配置好 ROS 2 的 Python 环境中安装轻量依赖：

```bash
python -m pip install -r scripts/requirements-walker-client.txt
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

> **注意**：切勿在板卡执行 `pip install -e .`，否则会引入不必要的 PyTorch/CUDA 等全套训练依赖。

### 2. 第一步：Dry-run 空跑验证（安全测试）

默认情况下运行脚本为 **Dry-run 模式，不构建任何控制 Publisher**，仅订阅传感器反馈并在接收到完整观测且底层 runner 处于 `POLICY` 模式时向服务端请求推理。

```bash
# 先 source 板卡 ROS 2 和机器人工作空间的 setup.bash
# source ~/ATOM_tk_ros2/install/setup.bash

python scripts/run_walker_bridge.py \
  --conversion-json "./conversion.json" \
  --host "192.168.31.135" --port "8848" \
  --prompt 'pick up the apple from the drawer with right hand, then place it on the cabinet.'
```

在此阶段，请确认：
- 网络连接畅通，收到服务端的初始化成功响应；
- 头部相机与关节状态正常刷新；
- 在终端观察通信延迟及返回的动作步长。

### 3. 第二步：现场挂绳保护与真机执行

真正执行必须由现场操作员在**完成安全悬吊保护、确认底层控制器和物理急停（E-stop）有效**后，添加执行参数：

```bash
python scripts/run_walker_bridge.py \
  --conversion-json "./conversion.json" \
  --host "192.168.31.135" --port "8848" \
  --prompt 'pick up the apple from the drawer with right hand, then place it on the cabinet.' \
  --execute \
  --robot-config "/home/nvidia/ATOM_tk_ros2/src/tienkung_bringup/config/walker_config.yaml" \
  --urdf "/home/nvidia/WholeBodyControl-PolicyTraining/assets/walker/urdf/walker_tienkung_ei_nofinger.urdf" \
  --publish-hands
```

关键参数说明：
- `--execute`：显式允许创建控制发布者并下发指令。
- `--robot-config`：实际机器人的 `walker_config.yaml` 配置文件路径。
- `--urdf`：包含 30 个身体关节限位的展开 URDF 模型路径。若关节顺序或限位与配置不匹配，程序将拒绝执行。
- `--publish-hands`：手部动作发布开关（默认关闭，若需驱动灵巧手需显式指定）。
- `--head-topic`：头部图像话题，默认 `/ob_camera_head/color/image_raw/compressed`。

### 4. ROS 2 话题与接口说明

板卡桥接节点涉及以下 ROS 2 话题：

| 话题名称 | 消息类型 | 作用 |
|---|---|---|
| `/ob_camera_head/color/image_raw/compressed` | `sensor_msgs/CompressedImage` | 头部相机 RGB 观测（默认压缩图） |
| `/tienkung/control_mode` | `tienkung_interfaces/ControlMode` | 当前机器人状态机模式（需为 POLICY） |
| `/tienkung/motion_reference` | `bodyctrl_msgs/MotionReference` | 身体目标参考姿态与底座速度发布 |
| `/walker/joint_states/...` | `sensor_msgs/JointState` | 关节状态反馈（用于 FK 补全与状态拼接） |
| `/walker/imu` | `sensor_msgs/Imu` | 姿态与重力方向计算 |
| 手部控制话题 | `sensor_msgs/JointState` | 双手各 6 维关节角度目标（`--publish-hands`） |

---

## 四、Walker 动作可视化与回放

### 1. 离线动作评测可视化 Web 界面

本地查看已保存的 Walker 推理输入、48 维预测/真实动作曲线和 URDF 三维关节回放。页面读取离线评测产物，在浏览器端利用 WebGL 完成 3D 渲染，不需要 GPU 推理。

#### 构建前端静态文件
```bash
npm --prefix web/walker_viewer ci
npm --prefix web/walker_viewer run build
```

#### 启动服务
```bash
python scripts/serve_walker_viewer.py \
  --run-dir /data/fastwam-runs/2026-10-28_08-45-25 \
  --conversion data/walker_teleop_wam/meta/conversion.json \
  --urdf ~/Repo/WholeBodyControl-PolicyTraining/assets/walker/urdf/walker_tienkung_ei.urdf \
  --port 8765
```

浏览器打开 `http://127.0.0.1:8765`。
- 目录需包含 `config.yaml`、`dataset_stats.json` 以及 `offline-action-eval/` 目录下的 `inputs.pt`、`metrics.json`、`actions_*.npz`。
- 支持样本切换、32 步时间轴回放、65 维初始状态、48 维动作曲线，以及真实 vs 预测动作的三维姿态对比。
- **注意**：此工具为**运动学目标回放**，非动力学仿真，不验证碰撞、力矩或站立平衡。

---

## 五、故障行为、安全机制与验证边界

1. **接管与姿态 Hold**：
   - 启动时首先以实测关节与姿态建立当前 hold；只有当收到连续有效观测、机器人处于 POLICY 模式并获得有效模型响应后，才以平滑斜坡渐进接管控制。
2. **超时与网络中断保护**：
   - 每步逐组检查反馈新鲜度。若网络超时、断线或观测过期，程序立即将底座平移与转向速度清零，并持续发布最后有效关节姿态进行原地保持，绝不自动重发未知状态的动作请求。
   - 退出桥接程序时会停止话题发布，现场操作人员必须预先完成控制权切回或急停保护。
3. **安全边界与限位**：
   - 程序内置 URDF 关节限位、手部 `[0, 1]` 范围以及底座移动速度阈值检查。越限时将触发报警。
   - **该边界检查不保证站立平衡、不进行碰撞检测，不能替代动力学限位与物理急停开关**。
4. **延迟与动作供给频率说明**：
   - 扩散模型去噪存在计算耗时（例如 RTX 6000 上 10 步去噪约需 1.3~1.6s，而一个 32 步 @ 30Hz chunk 仅覆盖约 1.07s 时间跨度）。
   - 当前同步 chunk 生成模式与图像往返传输**不能保证绝对连续的 30Hz 动作无缝供给**。在实机执行前，必须先在目标网络环境下实测往返延迟，合理设定 horizon 与超时参数。
5. **单元与回归测试**：
   ```bash
   PYTHONPATH=src python -m pytest -q \
     tests/test_walker_transport.py \
     tests/test_walker_policy.py \
     tests/test_walker_bridge.py \
     tests/test_walker_viewer.py
   ```
