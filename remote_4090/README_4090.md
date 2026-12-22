# Remote RTX 4090 (24 GB) 部署与迁移指南

所有本机暂存与待迁移资源统一存放在 `D:\运控学习\` 下：
- `D:\运控学习\data\`：真实 3DGS `.ply` 场景、COLMAP 数据集、M4-3 专家轨迹数据集（已 `.gitignore`）
- `D:\运控学习\checkpoints\`：M4-3 LoRA / DAgger 微调权重（已 `.gitignore`）
- `D:\运控学习\remote_4090\`：远程 Linux RTX 4090 一键部署、训练与 VLM 服务脚本

## 1. 环境初始化（4090 首次执行）
```bash
bash remote_4090/setup_4090_env.sh
# 如需直接用 Nerfstudio Splatfacto 训练原始 COLMAP 数据集：
INSTALL_NERFSTUDIO=1 bash remote_4090/setup_4090_env.sh
```

## 2. M4-1：训练或后处理真实 3DGS `.ply` 场景
```bash
# A) 已有 3DGS .ply（如 Mip-NeRF 360 / ScanNet / Polycam / Luma / Nerfstudio 导出）
python remote_4090/train_3dgs_scene.py \
    --mode postprocess \
    --input-ply data/raw_room.ply \
    --out-dir data/real_scenes \
    --scale-factor 1.0

# B) 从 COLMAP 目录端到端训练 30,000 步并自动地面水平对齐 + 生成本机轻量版
python remote_4090/train_3dgs_scene.py \
    --mode train \
    --colmap-dir data/my_room_colmap \
    --out-dir data/real_scenes
```
输出文件：
- `*_aligned_full.ply`：50~150 万高斯全精度版（留在 4090 用 `gsplat` 实时渲染）
- `*_aligned_local.ply`：3D 体素降采样轻量版（拷回本机 `D:\运控学习\data\` 用于 Windows 联调）
- `*_alignment_check.png`：侧视 Z=0 地面水平对齐与俯视 2D 障碍物投影检查图

## 3. M4-2：启动 `Qwen2.5-VL-7B-Instruct` 慢系统服务
在远程 4090 上启动 BF16 OpenAI-Compatible 服务：
```bash
bash remote_4090/serve_qwen_vl.sh
# M4-3 挂载 LoRA 微调权重时：
LORA_PATH=checkpoints/qwen25vl_rover_lora bash remote_4090/serve_qwen_vl.sh
```
在本机 Windows PowerShell 建立 SSH 端口转发并运行 V4 闭环：
```powershell
ssh -N -L 8000:127.0.0.1:8000 <user>@<4090-ip>
python v4_closed_loop.py --vla-backend remote_api --vla-url http://127.0.0.1:8000/v1/chat/completions
```
或在 4090 本机直接以 `gsplat` + `local_hf` / `remote_api` 跑全链路：
```bash
python v4_closed_loop.py --renderer gsplat --vla-backend remote_api --ply data/real_scenes/room_aligned_full.ply
```

## 4. M4-3：专家数据自动采集 + LoRA SFT + DAgger 闭环纠偏
```bash
# Step A: 自动采集 3,000~10,000 条图文-局部航点专家数据（默认落盘 data/vla_dataset/）
python collect_expert_data.py --mode expert --num-episodes 40 --scenes warehouse courtyard \
    --renderer gsplat --out-dir data/vla_dataset

# Step B: 先做纯 Python 数据完整性校验，再在 4090 上启动 BF16 + LoRA SFT 微调
# （端侧轻量部署可把 --model-id 改为 Qwen/Qwen2.5-VL-3B-Instruct）
python remote_4090/train_vla_lora.py --dry-run \
    --data-root data/vla_dataset --train-jsonl data/vla_dataset/train.jsonl --val-jsonl data/vla_dataset/val.jsonl
CUDA_VISIBLE_DEVICES=0 python remote_4090/train_vla_lora.py \
    --model-id Qwen/Qwen2.5-VL-7B-Instruct \
    --data-root data/vla_dataset \
    --train-jsonl data/vla_dataset/train.jsonl \
    --val-jsonl data/vla_dataset/val.jsonl \
    --out-dir checkpoints/qwen25vl_7b_sft_lora

# Step C: DAgger 第 1 轮（用 SFT-VLA 在 CBF-QP 护栏下跑闭环，自动采集偏差纠偏样本并合并）
python collect_expert_data.py --mode dagger --dagger-round 1 --num-episodes 15 \
    --vla-backend local_hf --lora-path checkpoints/qwen25vl_7b_sft_lora \
    --renderer gsplat --out-dir data/vla_dataset
CUDA_VISIBLE_DEVICES=0 python remote_4090/train_vla_lora.py \
    --resume-lora checkpoints/qwen25vl_7b_sft_lora \
    --data-root data/vla_dataset \
    --train-jsonl data/vla_dataset/train_dagger_r1.jsonl \
    --val-jsonl data/vla_dataset/val.jsonl \
    --out-dir checkpoints/qwen25vl_7b_dagger_r1

# Step D: 异步快慢系统 + Monte-Carlo 压测（严格单变量对比 Zero-Shot vs SFT vs DAgger 及 CBF ON/OFF）
python v4_closed_loop.py --renderer gsplat --vla-backend local_hf \
    --lora-path checkpoints/qwen25vl_7b_dagger_r1 \
    --async-mode threaded --monte-carlo 20 --dynamic-obstacles
```

## 5. 一键全自动断点续跑流水线（推荐在 `tmux` 中后台运行）
将 `Zero-Shot 基线 -> 专家采数 -> LoRA SFT -> DAgger R1 -> 最终单变量消融 + 报告图` 串联为一条命令（默认端侧轻量 `3B` 约 1~1.3 小时；支持断点续跑，设 `FORCE=1` 可强制重跑）：
```bash
tmux new -s m4
cd ~/3dgs-rover-planning-control
git pull origin main
# 默认跑 Qwen2.5-VL-3B-Instruct（GPU 0）
GPU_ID=0 bash remote_4090/run_m4_pipeline.sh 2>&1 | tee outputs/m4_pipeline.log
# 若改跑 Qwen2.5-VL-7B-Instruct（约 2~2.5 小时）：
# GPU_ID=0 MODEL_ID=Qwen/Qwen2.5-VL-7B-Instruct bash remote_4090/run_m4_pipeline.sh 2>&1 | tee outputs/m4_pipeline_7b.log
```
按 `Ctrl+B` 再按 `D` 离开后台（`tmux attach -t m4` 重连查看）。完成后从本机拉回报告与图表：
```powershell
scp -r fujiachen@100.83.149.114:~/3dgs-rover-planning-control/outputs/m4_ablation D:\运控学习\outputs\
```
