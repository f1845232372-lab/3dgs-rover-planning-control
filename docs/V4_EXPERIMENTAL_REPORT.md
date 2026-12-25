# 3DGS + Lightweight VLA + Safe Fast-Slow Navigation: V1–V4 Technical & Experimental Report

> **3DGS 场景下地面小车规控与端到端轻量 VLA 快慢双系统完整实验总报告（V1 → V4）**
>
> - **Repository**: `3dgs-rover-planning-control` (`main`)
> - **Milestones Completed**: V1 (3DGS Geometry + A\* + LQR/CBF) · V2 (EWA Render + M2 Depth Perception + M3 Splat-Loc) · V3 (4D Dynamic AGVs + GPU Smooth-MPPI) · **V4 (M4-1 Real 503k-Gaussian `.ply` + M4-2 Async Fast-Slow Watchdog + M4-3 LoRA SFT / DAgger & Zero-Shot Sim-to-Real)**

---

## 1. Executive Summary & System Evolution (V1 → V4)

本项目从零构建了一套**面向 3D Gaussian Splatting (3DGS) 场景的地面移动机器人规划、控制与端到端轻量 VLA（Vision-Language-Action）快慢双系统闭环架构**。全系统无需编译复杂仿真器，同时支持合成 4D 动态迷宫与**真实实拍 50 万+ 高斯 `.ply` 室内场景**，并将多模态大模型（`Qwen2.5-VL-3B/7B + LoRA`）的语义决策能力与确定性高频运动控制安全底座（`GPU-MPPI + 速度感知 2D 椭圆 CBF-QP`）解耦融合。

### 1.1 V4 Dual-System Architecture

```mermaid
flowchart LR
    subgraph Scene["3DGS / 4D Scene & Real .ply Ingestion (M4-1)"]
        PLY["Real 3DGS .ply (500k+ splats)\nor 4D Synthetic Warehouse"]
        ALIGN["RANSAC Ground Leveling\n+ Room-Scale Calibration\n+ Floor-Supported BFS"]
        REND["Unified GSplatRenderer\n(gsplat CUDA / PyTorch EWA)"]
        PLY --> ALIGN --> REND
    end

    subgraph Slow["Slow System: 0.5-1.5 Hz Semantic Planner (M4-2 / M4-3)"]
        TOPO["Route A Topological\nSubgoal Graph"]
        VLA["Qwen2.5-VL-3B + LoRA\n(SFT / DAgger R1)"]
        WD["AsyncVLARuntime\nDelay Re-Anchoring +\n3-State Fail-Safe Watchdog"]
        TOPO --> VLA --> WD
    end

    subgraph Fast["Fast System: 55-90 Hz Deterministic Safety Base (V1-V3)"]
        PERC["M2 FPV Depth\nNovelty Mapper"]
        LOC["M3 Splat-Loc\nPose Refinement"]
        MPPI["GPU Smooth-MPPI\n(K=1024, H=32, 4D Pred)"]
        CBF["Velocity-Aware\n2D Ellipsoid CBF-QP"]
        ROVER["Diff-Drive Rover\nKinematics + Delay"]
        PERC --> MPPI
        LOC --> MPPI
        MPPI --> CBF --> ROVER
    end

    REND -->|"384x288 RGB"| VLA
    REND -->|"Median / Expected Depth"| PERC
    REND -->|"48x36 Differentiable RGBD"| LOC
    WD -->|"Local Ego Waypoints + Speed\n(or Safe Degrade / E-Stop)"| MPPI
    ROVER -->|"Pose (x, y, theta, v)"| REND
    ROVER -->|"Odom + State"| WD
```

### 1.2 Milestone Capability Matrix (V1 → V4)

| 阶段 | 核心突破 | 代表模块 | 关键验收指标 |
| :--- | :--- | :--- | :--- |
| **V1** | 3DGS 几何碰撞建模 + ESDF A\* + 样条时间参数化 + LQR + 2D 椭圆 CBF-QP | `gaussian_scene.py`, `planner.py`, `controller.py` | 仓库迷宫精确椭圆距离、`0` 碰撞、规划 `~150 ms` |
| **V2** | 纯 PyTorch GPU 可微 EWA 渲染（M1）+ FPV 深度未知障碍发现（M2）+ `Splat-Loc` 可微位姿纠偏（M3） | `renderer.py`, `perception.py`, `localizer.py` | 去上帝视角在线发现未建图障碍并抑制里程计漂移 |
| **V3** | 4D 巡航移动 AGV + GPU 并行 Smooth-MPPI（`K=1024, H=32`）+ Dynamic-SLAM 遮挡掩码 | `dynamic_obstacles.py`, `mppi_controller.py` | `~80 Hz` 实时 4D 时空避让、动态速度感知 CBF |
| **V4 (M4-1)** | 真实 50 万+ 高斯 `.ply` 自动地面拉平、尺度自标定、地板支撑拓扑路由与 `gsplat` CUDA 渲染 | `gsplat_renderer.py`, `gaussian_scene.py`, `remote_4090/colab_m4_real_ply.ipynb` | `playroom.ply`（503,447 高斯）`255–446 FPS` 渲染，`CTE 0.008 m` |
| **V4 (M4-2)** | 快慢异步双系统、延迟轨迹重锚定、三态 Fail-Safe Watchdog 与蒙特卡洛压测 | `vla_planner.py`, `async_vla_runtime.py`, `v4_closed_loop.py` | 幻觉/噪声 VLA 下 `CBF OFF 440` 碰撞 → `CBF ON 0` 碰撞 |
| **V4 (M4-3)** | 自动化专家/DAgger 采集、路线 A 子目标引导、`Qwen2.5-VL-3B` LoRA 微调与零样本 Sim-to-Real 迁移 | `collect_expert_data.py`, `remote_4090/train_vla_lora.py`, `remote_4090/colab_m4_pipeline.ipynb` | 离线 `ADE` 降 **3.4×**（`0.102 m`）；实拍客厅零样本 Sim-to-Real **一次成功（`4.1 s`, `0` 碰撞）** |

---

## 2. M4-2 Fast-Slow Asynchronous Safety Base & Hallucination Ablation

端到端 VLM/VLA 在推理时存在两大核心工程痛点：**数百毫秒至数秒级的高延迟**，以及**视觉幻觉/非结构化输出导致的危险航点**。M4-2 通过三层确定性机制保证“慢系统可以犯错或卡顿，但快系统绝不撞车”：

1. **延迟动作重锚定（Delay Re-Anchoring）**：将 $t_{\text{obs}}$ 时刻观测推理得到的自车系局部航点，经精确刚体变换 $T_{\text{ego}}(t_{\text{obs}} \to t_{\text{now}})$ 变换至当前时刻车体系，消除慢推理期间的位姿错位。
2. **三态失效保护看门狗（3-State Fail-Safe Watchdog）**：监控帧龄（age）与连续解析失败次数，自动在 `HEALTHY` → `STALE_DEGRADED`（限速切回保守跟踪）→ `FAILED_SAFE_STOP`（平滑受控刹停）间切换，慢系统恢复后自动解除降级。
3. **高频 GPU-MPPI + 速度感知 2D 椭圆 CBF-QP 安全滤波**：将 VLA 局部航点转化为短视界参考轨迹，在 `55–90 Hz` 闭环内经 GPU-MPPI 滚动优化与速度感知 CBF-QP 投影，确保小车前置控制点始终满足安全控制障碍函数约束。

### 2.1 Single-Variable Safety Ablation under Noisy / Hallucinating VLA

在同一随机种子、同一 4D 移动 AGV 集群与同一带高斯噪声/方向幻觉的 VLA 输出下，对比三种快系统底层配置（运行 `python v4_closed_loop.py --cbf-ablation` 复现）：

![V4 Single-Variable Safety Ablation under Noisy VLA](assets/v4_cbf_safety_ablation.png)

- **左图（`Executed Trajectories under Noisy / Hallucinating VLA`）**：红色虚线 `Noisy-VLA + LQR (CBF OFF)` 直接穿过红色隔墙与黄色未建图障碍区；橙线 `Noisy-VLA + LQR + CBF-QP (ON)` 与蓝线 `Noisy-VLA + GPU-MPPI + CBF-QP (ON)` 均被确定性安全边界实时拦截并绕开障碍物。
- **右图（`Single-Variable Safety Ablation (Same VLA Seed & Dynamic AGVs)`）**：
  - 红色虚线 `Noisy-VLA + LQR (CBF OFF) [Col=440]` 多次深陷黑色虚线 `Collision Boundary (0 m)` 以下（最差侵入约 `-0.45 m`，累计 **440 步碰撞**）；
  - 橙线 `Noisy-VLA + LQR + CBF-QP (ON) [Col=0]` 与蓝线 `Noisy-VLA + GPU-MPPI + CBF-QP (ON) [Col=0]` 全程保持在 `0 m` 安全线以上，实现 **0 碰撞（100% 零碰撞）**；且蓝线（MPPI+CBF）凭借前瞻滚动优化，曲线显著更平稳、安全裕度更高。

### 2.2 Local End-to-End Fast-Slow Verification (`RTX 3060 Laptop 6 GB`)

在本地 `warehouse` 高难三隔墙迷宫 + 4D 移动 AGV + 随机未建图障碍 + `sim_delayed = 0.60 s` 异步延迟压测中（`seeds 100..102`，Mock 专家 VLA 联调）：
- **成功率**：`3 / 3 (100%)`
- **零碰撞率**：`100%`（`0` 步碰撞），最差最小安全距离 `WorstClr = +0.0869 m`
- **快系统控制频率**：`MeanHz = 82 Hz`

---

## 3. M4-3 Automated Expert Collection, Route A Architecture & Single-Variable Ablation

全部 M4-3 训练与闭环消融在 **Google Colab Pro NVIDIA L4 (22.5 GB VRAM)** 上完成，数据与 LoRA 权重持久化至 Google Drive，严格遵守单变量对照原则（同一合成仓库迷宫 `warehouse`、同一 `seeds 100..107` 8 回合蒙特卡洛集、同一 4D 移动 AGV + 随机未建图木箱、`sim_delayed = 0.80 s`）。

### 3.1 Architecture Leap: Route A Semantic Subgoal Conditioning (`7B No-Cue` vs `3B Route A`)

早期 `Qwen2.5-VL-7B` 无子目标提示基线虽然达到了 `100%` JSON 格式解析率，但由于仅看单帧局部 RGB 与长段自然语言指令，在对称三隔墙仓库中难以判断当前处于哪个门洞阶段（`ADE = 0.351 m`）。引入 **Route A 工业级语义拓扑子目标图（`Current active subgoal cue` + 均衡 50/50 双场景正反向专家采集）** 后，参数量减半以上的 `Qwen2.5-VL-3B` 离线精度反而大幅反超：

| Checkpoint / 配置 | 基座参数量 | 子目标提示 (Route A) | Eval Samples | JSON Parse Rate | Action Acc | **ADE (m) ↓** | **FDE (m) ↓** | **Speed MAE (m/s) ↓** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SFT-VLA (LoRA) | 7B | 无 | 120 | 100.0% | 53.3% | 0.391 | 0.576 | 0.015 |
| DAgger-VLA (Round 1) | 7B | 无 | 120 | 100.0% | 53.3% | 0.351 | 0.520 | 0.014 |
| **SFT-VLA (LoRA)** | **3B** | **有 (`Current active subgoal cue`)** | 120 | **100.0%** | **56.7%** | **0.116** | **0.244** | **0.000** |
| **DAgger-VLA (Round 1)** | **3B** | **有 (`Current active subgoal cue`)** | 120 | **100.0%** | 52.5% | **0.102** | **0.183** | **0.001** |

> **关键结论**：引入路线 A 子目标上下文后，`3B DAgger-VLA` 相比 `7B` 无提示基线，航点 **ADE 降低 3.4×（`0.351 → 0.102 m`）**、**FDE 降低 2.8×（`0.520 → 0.183 m`）**、速度预测误差近乎归零（`0.001 m/s`），同时推理与训练显存占用降低近半。

### 3.2 Closed-Loop Synthetic Warehouse Monte-Carlo Ablation (`Qwen2.5-VL-3B`, 8 eps/group)

在定位并修复两大闭环系统级根因（commit `77a06bf`，详见第 3.3 节）后，**不重新训练权重、直接复测同一批 3B LoRA 权重**，得到严格单变量闭环对比结果：

| Model / Safety Mode | Episodes | **Success Rate ↑** | **Zero-Col Rate ↑** | Total Col Steps ↓ | **Worst Min Clear (m) ↑** | **P05 Clear (m) ↑** | Fast Loop (Hz) | E-Stop Eps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Zero-Shot 3B VLM | 8 | 0.0% (0/8) | 100.0% | 0 | +0.0905 | +0.0908 | 77 | 4 / 8 |
| SFT-VLA (LoRA) | 8 | 12.5% (1/8) | 87.5% | 14 | -0.0484 | -0.0021 | 75 | 0 / 8 |
| **DAgger-VLA + CBF ON** | 8 | **25.0% (2/8)** | **100.0%** | **0** | **+0.0758** | **+0.0809** | 76 | **0 / 8** |
| **DAgger-VLA + CBF OFF** | 8 | **50.0% (4/8)** | **100.0%** | **0** | +0.0284 | +0.0302 | 81 | **0 / 8** |

![V4 M4-3 Single-Variable Ablation](assets/m4_ablation_3b_route_a.png)

- **图 A（`A. Offline Validation (val.jsonl, N=120)`）**：蓝色柱 `ADE (m)` 与橙色柱 `FDE (m)` 清晰展示 Route A 带来的 `3.4×` 离线轨迹误差骤降。
- **图 B（`B. Warehouse Closed-Loop MC (8 eps/group)`）**：绿色柱 `Success Rate (%)` 从 Zero-Shot 的 `0%` 依次跃升至 `12.5%`（SFT）、`25%`（DAgger + CBF ON）与 `50%`（DAgger + CBF OFF）；紫色柱 `Zero-Collision Rate (%)` 显示 DAgger 彻底消除了 SFT 的 `14` 步分布偏移碰撞，恢复 `100%` 零碰撞。
- **图 C（`C. Safety-Liveness Tradeoff (Clearance)`）**：对比红色柱 `Worst Min Clearance (m)` 与天蓝柱 `P05 Clearance (m)`，开启 `CBF-QP` 将最差障碍物安全裕度从 `+0.0284 m` 提升至 **`+0.0758 m`（提升 2.7×）**，P05 安全裕度从 `+0.0302 m` 提升至 **`+0.0809 m`（提升 2.7×）**，呈现出教科书级的 **Safety–Liveness Tradeoff（安全裕度 vs 窄门通过活性权衡）**。

### 3.3 Key Engineering Root-Cause Fixes (`77a06bf`)

在初版 3B 闭环评测（`0/8`）的排障中，通过逐帧对比 `mc01_trace.json` 发现了两个极具代表性的 Sim/感知工程陷阱并彻底根治：
1. **`gsplat` 期望深度导致 M2 深度构图产生假墙**：`gsplat 1.5.3` 的 `render_mode="RGB+ED"` 输出混合背景的期望深度，配合低不透明度阈值（`min_opacity=0.05`）会使 M2 `DepthObstacleMapper` 在空走廊中误检出 `86–343` 个幻影体素墙；而抗飞点中值深度（`TorchGaussianRenderer`, `min_opacity=0.20`）在完全相同位姿下误检为 `0`。我们在 `GSplatRenderer` 中引入自适应后端路由（`gsplat_min_gaussians=15000`）：紧凑合成场景自动走精确中值深度渲染，大点数真实 `.ply` 自动走原生 `gsplat` CUDA。
2. **保守 `YIELD 0.20 m/s` 低速死循环**：旧专家标签规则把起步低速误标为 `YIELD (0.20 m/s)`，导致推理端陷入“越慢越 YIELD”的闭环减速陷阱；引入非 `STOP` 长程航点巡航保底（`min_cruise = 0.52 m/s`）并修正采集标签逻辑后，无需重训即直接打通闭环成功率。

---

## 4. M4-1 Real-World 503k-Gaussian `.ply` Ingestion & Zero-Shot Sim-to-Real Transfer

为验证整套系统不仅限于合成积木世界，我们将真实世界重建的高密度 3DGS 点云 **[`playroom.ply`](https://huggingface.co/datasets/dylanebert/3dgs)（原始 `608,130` 高斯球，去噪对齐后 `503,447` 高斯球）** 完整接入 V3 与 V4 闭环，并在 **Colab Pro L4** 上使用原生 `gsplat` CUDA 进行了全点数渲染与零样本 Sim-to-Real 迁移验证。

### 4.1 Automated Real-`.ply` Ingestion Pipeline

针对未经度量标定、坐标系随机倾斜的真实 COLMAP/3DGS `.ply`，我们在 `gaussian_scene.py` 中实现了全自动几何标准化管线：
1. **RANSAC 自动地面拉平（`align_scene_to_ground`）**：尺度自适应 RANSAC 拟合最大地板支撑面，将 `playroom.ply` 原始 **`114.08°` 严重倾斜**自动扶正至水平面 `Z = 0`（地面内点占比 `28.6%`）。
2. **房间尺度自动标定（`calibrate_room_scale`）**：基于室内垂直层高分布自动估算缩放因子（`playroom.ply` 自动放大 `1.86×` 至真实室内尺度约 `3.8 m × 3.5 m`、天花板 `~2.6 m`）。
3. **地板支撑最大连通域起终点发现（`find_navigable_start_goal`）**：将 2D 自由栅格与真实重建地板高斯投影支撑区求交，再经最大连通分量过滤与双遍测地线 BFS 直径搜索，彻底杜绝起终点误落入墙外真空区域。

![Real Playroom RANSAC Leveling & 2D Obstacle Projection](assets/playroom_alignment_check.png)

- **左图（`Side View (Tilt Corrected 114.1 deg)`）**：原始倒置倾斜 `114.1°` 的实拍点云被精准拉平至绿色虚线 `Aligned Floor (Z=0)`，机器人避障高度带由橙色点线 `z_min=0.16m` 与红色点线 `z_max=1.25m` 界定。
- **右图（`Top-Down Navigable Obstacles (3,348 2D ellipses)`）**：清晰提取出四面墙体、左侧婴儿车、右上方茶几/玩具区与储物柜的 `3,348` 个 2D 障碍椭圆，绿点 `Auto Start` 与橙星 `Auto Goal` 精准落在室内最大连通地板域两端。

### 4.2 Full 503,447-Gaussian Real-Scene V3 Navigation (`gsplat` CUDA)

| 运行平台与配置 | 高斯球数量 | 渲染后端 | 规划耗时 | Mean / Max CTE | Min Clearance | CBF Active | 控制频率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 本地 RTX 3060 6 GB（体素抽稀 `LQR+CBF`） | 32,000 | PyTorch EWA | 124.3 ms | `0.009 / 0.023 m` | `+0.095 m` | 11 / 73 | **214 Hz** |
| **Colab L4 22.5 GB（全量 `GPU-MPPI+CBF`）** | **503,447** | **`gsplat` CUDA** | 实时 | **`0.008 / 0.023 m`** | **`+0.156 m`** | **0 / 79** | **实时渲染** |

![Real 503k Playroom First-Person RGB & Depth Keyframes](assets/playroom_v3_fpv_keyframes.png)

> **画质与深度核验**：503,447 全量高斯 `gsplat` CUDA 渲染还原了实拍木地板纹理、彩虹条纹地毯、婴儿车、白色储物柜与书架；下排深度图平滑锐利（`min depth = 0.46–0.61 m`，`clr = 0.16–0.68 m`），三联实拍导航动图见 [playroom_v3_nav.gif](assets/playroom_v3_nav.gif)。

### 4.3 Strict Single-Variable Zero-Shot Sim-to-Real Transfer (`playroom.ply`, 503k Gaussians)

将**仅在合成仓库/庭院训练、从未见过任何真实世界照片的 3B DAgger-VLA LoRA 权重**，直接部署至真实 503,447 高斯 `playroom.ply` 客厅，与同基座 Zero-Shot `Qwen2.5-VL-3B` 进行严格单变量对照（`sim_delayed = 0.40 s`, `GPU-MPPI + CBF-QP`, 原生 `gsplat` CUDA）：

| 指标 | Zero-Shot Qwen2.5-VL-3B | **DAgger-VLA (3B LoRA, 零真实微调)** | 对比结论 |
| :--- | :---: | :---: | :--- |
| **任务结果 (`Success`)** | `False (timeout, 64.0 s)` | **`True (goal_reached, 4.1 s)`** | **0 → 100% 跨现实域一次达标** |
| **行驶路径长度 (`Path`)** | `5.78 m`（偏航困于楼梯角落） | **`1.87 m`**（顺滑斜穿地毯直达） | 路径缩短 **67.6%** |
| **终点误差 (`Goal Err`)** | `2.220 m` | **`0.435 m`** | 精准抵达目标捕获圈 |
| **最小安全裕度 (`Min Clearance`)** | `+0.082 m` | **`+0.156 m`** | 安全裕度提升 **1.9×** |
| **碰撞步数 / CBF 介入** | `0` 碰撞 / `8` 次 CBF | **`0` 碰撞 / `0` 次 CBF** | 零碰撞且全程无需底盘硬拉 |
| **JSON 解析率 (`vla_parse_rate`)** | `82.0%` | **`100.0%`** | 实拍域下结构化输出零失真 |
| **Watchdog 降级 / 急停** | `30` 步降级 / `0` 急停 | **`0 / 0`** | 全程 `HEALTHY` |
| **慢系统决策次数** | `82` 次 | **`6` 次** | 高效收敛 |
| **快系统控制频率 / 503k `gsplat` 渲染** | `68 Hz` / `2.24 ms` (`~446 FPS`) | **`69 Hz` / `3.92 ms` (`~255 FPS`)** | 50 万实拍高斯达实时级 |

#### 对照看板 1：Zero-Shot Qwen2.5-VL-3B（失败基线，但安全底座守住 0 碰撞）

![Zero-Shot 3B Baseline in Real 503k Playroom](assets/playroom_v4_zero_shot.png)

- **左上轨迹图**：红线 `Rover Executed Path` 偏离橙星 `Goal`，驶入左下走廊死角（右上 FPV `t=9.4s` 与 `t=13.8s` 清晰拍到实拍木质楼梯间）。
- **左下曲线图**：蓝虚线 `Distance to Goal (m)` 在 `t≈6 s` 降至 `~0.95 m` 后反向反弹回 `2.22 m` 并持续徘徊；绿线 `Min Obstacle Clearance (m)` 在快系统保护下全程高于红虚线 `Collision Boundary (0 m)`。
- **右下控制图**：出现多段浅黄色 `Watchdog Degraded` 降级带（`30` 步）与橙点 `CBF Intervened`（`8` 次），最终 `0` 碰撞超时结束。

#### 对照看板 2：DAgger-VLA 3B LoRA（零样本 Sim-to-Real 迁移成功）

![DAgger-VLA 3B LoRA Zero-Shot Sim-to-Real Success in Real 503k Playroom](assets/playroom_v4_dagger_sim2real.png)

- **左上轨迹图**：青线 `VLA Local Waypoints (Slow)` 与红线 `Rover Executed Path` 沿彩虹地毯划出一条顺滑弧线直奔橙星 `Goal`，仅 6 次慢决策（`4.1 s`）即抵达白色储物柜前。
- **左下曲线图**：蓝虚线 `Distance to Goal (m)` 从 `2.22 m` 单调平滑降至 `0.435 m`；绿线 `Min Obstacle Clearance (m)` 从 `+0.156 m` 稳步抬升至 `+0.49 m`，全程远高于橙点线 `Tight Margin (0.10 m)`。
- **右下控制图**：蓝线 `v_cmd (m/s)` 平稳巡航在 `0.45–0.59 m/s`，零 Watchdog 降级、零 CBF 介入、零碰撞，验证了**“纯合成 3DGS 训练的轻量导航 VLA + 确定性安全快系统”具备真实的零样本跨现实域迁移能力**。

---

## 5. Verification, Reproducibility & V5 Roadmap

### 5.1 Automated Verification Suite (`tests_v4.py`: 6/6 PASS)

执行 `python -u tests_v4.py` 可在单机数秒内完成 6 项核心端到端单元测试：
1. **倾斜真实 `.ply` 自动对齐与地板路由**：24° 倾斜合成 `.ply` → RANSAC 自动拉平 + `calibrate_room_scale` + `find_navigable_start_goal` + 50 万高斯体素降采样（`~222 ms`）。
2. **`GSplatRenderer` 统一渲染接口**：可微渲染梯度回传 + `384×288` VLM 输入帧渲染。
3. **中英文语义地标与 Route A 拓扑连接点解析**：验证 `zone2_entry` 保留与子目标推进。
4. **`YIELD` 低速保底与长航点巡航保护**：确保非 `STOP` 长程航点维持安全巡航速度且不干扰 `STOP` / Watchdog。
5. **异步 Watchdog 三态流转与恢复**：`HEALTHY → STALE_DEGRADED → FAILED_SAFE_STOP → HEALTHY` 自动状态机闭环。
6. **M4-3 数据采集与防泄漏划分**：验证 `Current active subgoal cue:` 提示词一致性与 Train/Val 回合级零重叠。

### 5.2 One-Click Reproduction

- **云端复现 M4-3 合成消融流水线（Colab Pro L4）**：运行 [`remote_4090/colab_m4_pipeline.ipynb`](../remote_4090/colab_m4_pipeline.ipynb)（支持 Google Drive 断点续跑与自动释放 GPU）。
- **云端复现 M4-1 真实 503k `.ply` Sim-to-Real（Colab Pro L4）**：运行 [`remote_4090/colab_m4_real_ply.ipynb`](../remote_4090/colab_m4_real_ply.ipynb)（内置 `playroom` / `drjohnson` / `room` 一键切换，约 5 分钟完成）。
- **本地验证（Windows / Linux + CUDA）**：
  ```powershell
  python -u tests_v4.py
  python v4_closed_loop.py --cbf-ablation
  python v4_closed_loop.py --vla-backend mock --scene warehouse --dynamic-obstacles --async-mode sim_delayed --sim-latency 0.6 --monte-carlo 3
  python main.py --ply data\real_scenes\playroom_aligned_local.ply --auto-scale --controller lqr
  ```

### 5.3 Known Limitations & Next-Stage V5 Roadmap

1. **合成迷宫多轮干净数据 DAgger**：现有 3B LoRA 权重训练于 `77a06bf` 修复前的数据集（含部分 `YIELD` 保守样本）；基于干净数据再采集并迭代 1 轮 DAgger，有望将合成三隔墙迷宫 `CBF ON` 成功率由 `25%` 进一步推升至 `75%+`。
2. **更大尺度多房间真实 3DGS 场景**：扩展至 `drjohnson.ply`（~95 万高斯、多房间穿门）或手机 Luma / Polycam 实拍实验室走廊 `.ply`，结合长程拓扑路网测试跨房间语义导航。
3. **ROS 2 实体小车部署封装（V5）**：将 `AsyncVLARuntime` + `GPU-MPPI` + `CBF-QP` 封装为标准 ROS 2 节点（订阅 `/odom` 与 `/camera/rgb/image_raw`，发布 `/cmd_vel`），衔接地盘实机部署。
