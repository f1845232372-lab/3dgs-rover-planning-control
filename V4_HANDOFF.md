# V4 接续说明（新开窗口首轮必读）

## 1. 当前项目基线（已完成并推送 GitHub）
- **本地工作目录**：`D:\运控学习`（所有后续代码、迁移数据、模型权重均放在 `D:\`，避免占用 `C:\`）
- **GitHub 仓库**：`https://github.com/f1845232372-lab/3dgs-rover-planning-control`
- **当前最新提交**：`main` 分支 `34207e6`（工作区干净，V1 + V2 + V3 全部验收通过）

### 现有代码模块
| 文件 | 阶段 | 核心功能 |
| :--- | :---: | :--- |
| `gaussian_scene.py` | V1/V2 | 合成 3DGS 仓库迷宫（5,372 高斯）与 `.ply` 解析、2D 椭圆投影与 KD-Tree 精确距离 |
| `planner.py` | V1/V2 | ESDF 引导 8 邻域 A*、占据栅格预过滤视线剪枝（~150 ms）、三次样条与加速度受限速度规划 |
| `controller.py` | V1/V2/V3 | 差速小车模型、离散 LQR / Pure Pursuit、速度感知动态 `CBF-QP` 安全滤波器、侧向抓地限幅 |
| `renderer.py` | V2-M1/V3 | 纯 PyTorch GPU 可微 EWA 3DGS 第一视角渲染器（支持期望深度、抗飞点中值深度与 4D 动态高斯更新） |
| `perception.py` | V2-M2/V3 | FPV 中值深度反投影、静态地图 EDT 新奇体素确认与动态目标掩码，在线发现未知静态障碍 |
| `localizer.py` | V2-M3/V3 | 轮速里程计漂移模拟 + 最小版 `Splat-Loc` 可微渲染位姿纠偏（含 Dynamic-SLAM 前景遮挡离群掩码） |
| `dynamic_obstacles.py` | V3 | 4D 移动巡航 AGV 集群（精确位置/速度 `p(t), v(t)` 及 3D 高斯立柱） |
| `mppi_controller.py` | V3 | 纯 PyTorch CUDA 并行 Smooth-MPPI（`K=1024, H=32` 前瞻 `1.28 s`，GPU 静态 ESDF + 4D 动态预测，~80 Hz） |
| `visualizer.py` / `main.py` | V1~V3 | 4 联仪表盘、FPV 关键帧、三联动画导出与完整 CLI 压测入口 |

---

## 2. 硬件与环境约定
- **本机开发环境**：Windows + PowerShell 5.1，`Python 3.9.11`，`PyTorch 2.6.0+cu124`，`RTX 3060 Laptop 6 GB`，`16 GB RAM`，`D:\` 可用约 85 GB。
- **远程训练/大模型算力**：远程 Linux `RTX 4090 24 GB`（**无需考虑机时成本**）；所有需要从本机迁移/暂存的文件统一放在 `D:\`（如 `D:\运控学习\data\`、`D:\运控学习\checkpoints\`）。
- **Git 推送约定**：本机 PowerShell 在 `D:\运控学习` 下推送（已配代理 `http://127.0.0.1:7890`）。

---

## 3. V4 既定目标与三步路线（3DGS + 轻量 VLA + 安全规控快慢系统）
- **核心架构**：
  - **慢系统（0.5~1 Hz）**：轻量 VLM/VLA（`Qwen2.5-VL-7B`，远程 4090 BF16 / 本机可 Mock 联调），看第一视角高画质 3DGS 画面 + 自然语言多步语义任务，输出结构化局部航点/语义动作。
  - **快系统（25~80 Hz）**：无缝复用现有 V3 `GPU MPPI + 速度感知 CBF-QP + M2 深度感知 + M3 Splat-Loc` 保底 0 碰撞。
- **三步里程碑**：
  1. **M4-1（真实 3DGS 场景接入）**：编写 `gsplat_renderer.py`（兼容 50~150 万高斯球 `.ply` 实时渲染）+ `gaussian_scene.py` 大点数 `.ply` 自动地面水平对齐与体素降采样 + 远程 4090 场景训练脚本。
  2. **M4-2（快慢系统零样本闭环）**：编写 `vla_planner.py`（本机 Mock 联调 + 远程 4090 `Qwen2.5-VL-7B` 接入），跑通自然语言指令 → VLM 航点 → `MPPI + CBF-QP` 闭环并建立零样本基线。
  3. **M4-3（专家数据采集 + LoRA SFT + DAgger 导航 VLA）**：用 `A* + MPPI` 自动采集 3,000~10,000 条图文-航点专家数据，在 4090 上完成 LoRA 微调与 1~2 轮 DAgger 纠偏迭代，输出严格单变量消融对比（Zero-Shot VLM vs SFT-VLA vs DAgger-VLA，以及有无 CBF-QP 安全率对比）。

---

## 4. 协作偏好提醒
- 回答保持**精炼、直击重点**；图表汇报按**严格单变量对照**整理，介绍曲线时标明准确颜色与图例英文原名。
- 后续工作全部围绕本机 `D:\运控学习` 展开，需要迁移到远程 4090 的文件/脚本统一放在 `D:\` 下管理。
