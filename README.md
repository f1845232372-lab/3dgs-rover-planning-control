# 3DGS-Rover: 3D Gaussian Splatting + Lightweight VLA + Safe Fast-Slow Navigation (V1–V4)

> **零编译、端到端工业级 3DGS 地面机器人规控与轻量 VLA 快慢双系统工程**
>
> 完整跑通 **“真实 50 万+ 高斯 `.ply` 自动对齐与 `gsplat` 实时渲染 + 轻量 `Qwen2.5-VL-3B` LoRA/DAgger 语义慢系统 + GPU 并行 Smooth-MPPI / 速度感知 2D 椭圆 CBF-QP / M2 深度感知 / M3 Splat-Loc 安全快系统”** 闭环，并在未见过的真实 503,447 高斯实拍客厅（`playroom.ply`）上验证了**零样本 Sim-to-Real 迁移（`0% → 100%` 达标、`0` 碰撞、`255–446 FPS` 渲染）**。

<p align="center">
  <img src="docs/assets/playroom_v3_nav.gif" alt="Real 503k-Gaussian 3DGS Playroom Rover Navigation" width="88%">
  <br>
  <em>Real-World 503,447-Gaussian <code>playroom.ply</code> Navigation via Native <code>gsplat</code> CUDA + GPU-MPPI + CBF-QP (Mean CTE 0.008 m, Min Clearance +0.156 m, 0 Collisions)</em>
</p>

📄 **完整答辩级/工程级实验总报告**：[**`docs/V4_EXPERIMENTAL_REPORT.md`**](docs/V4_EXPERIMENTAL_REPORT.md)（含 V1→V4 架构图、单变量消融数据、根因复盘与全部高清看板）

---

## 1. 核心成果速览（Key Benchmarks）

### 1.1 真实 503,447 高斯实拍场景零样本 Sim-to-Real 迁移（`playroom.ply`）

两对照组采用完全相同的真实 503k 高斯客厅、原生 `gsplat` CUDA 渲染、`sim_delayed = 0.40 s` 异步延迟与 `GPU-MPPI + CBF-QP` 快系统，**唯一变量为是否挂载仅在合成仓库/庭院微调的 3B LoRA 权重（零真实世界训练图像）**：

| 对比组 (`Qwen2.5-VL-3B`) | 任务结果 | 路径长度 | 终点误差 | 最小安全裕度 | 碰撞 / CBF | JSON 解析率 | Watchdog 降级 | 快循环 / 503k 渲染 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Zero-Shot VLM 基线 | `False (timeout 64.0s)` | 5.78 m | 2.220 m | +0.082 m | `0` / `8` | 82.0% | 30 步 | `68 Hz` / `2.24 ms` |
| **DAgger-VLA (3B LoRA, Sim-to-Real)** | **`True (goal_reached, 4.1s)`** | **1.87 m** | **0.435 m** | **+0.156 m (1.9×)** | **`0` / `0`** | **100.0%** | **0 步** | **`69 Hz` / `3.92 ms`** |

<p align="center">
  <img src="docs/assets/playroom_v4_dagger_sim2real.png" alt="DAgger-VLA 3B Zero-Shot Sim-to-Real in Playroom" width="88%">
</p>

### 1.2 合成 4D 动态仓库迷宫严格单变量消融（Colab Pro L4，`Qwen2.5-VL-3B`，Route A）

- **离线验证（`val.jsonl`, `N=120`）**：引入 Route A 语义拓扑子目标引导后，**3B DAgger-VLA** 相比无提示 **7B DAgger** 实现 **3.4× 更低 ADE**（`0.351 m → 0.102 m`）、**2.8× 更低 FDE**（`0.520 m → 0.183 m`），`JSON Parse Rate = 100.0%`，`Speed MAE = 0.001 m/s`。
- **闭环蒙特卡洛（8 eps/group，4D 动态 AGV + 未建图障碍 + `0.80 s` 异步延迟）**：
  - `Zero-Shot 3B VLM`：`0/8 (0%)` 成功，`100%` 零碰撞，`WorstClr = +0.0905 m`，`77 Hz`
  - `SFT-VLA (LoRA)`：`1/8 (12.5%)` 成功，`87.5%` 零碰撞（`14` 碰撞步），`75 Hz`
  - **`DAgger-VLA + CBF ON`**：**`2/8 (25.0%)` 成功，`100%` 零碰撞（`0` 碰撞），`WorstClr = +0.0758 m`（比 CBF OFF 高 2.7×）**，`76 Hz`
  - **`DAgger-VLA + CBF OFF`**：**`4/8 (50.0%)` 成功，`100%` 零碰撞，`WorstClr = +0.0284 m`**，`81 Hz`

<p align="center">
  <img src="docs/assets/m4_ablation_3b_route_a.png" alt="V4 M4-3 Single-Variable Ablation Chart" width="94%">
</p>

---

## 2. 核心架构与代码索引

| 文件 | 阶段 | 核心功能 |
| :--- | :---: | :--- |
| `gaussian_scene.py` | V1 / M4-1 | 合成 3DGS 场景与真实 `.ply` 解析、**RANSAC 自动地面拉平**、**房间尺度自标定**、**地板支撑 BFS 起终点发现**、体素降采样、2D 椭圆投影与 KD-Tree 精确距离 |
| `gsplat_renderer.py` | M4-1 | 统一 3DGS 渲染接口：大点数实拍 `.ply` 自动调用原生 `gsplat` CUDA（503k 高斯 `255–446 FPS`），紧凑合成场景自动切回精确中值深度 PyTorch 渲染器 |
| `renderer.py` | V2 / V3 | 纯 PyTorch GPU 向量化可微 EWA Splatting：支持可微期望深度、抗飞点中值深度与 4D 动态高斯更新 |
| `perception.py` | V2-M2 | FPV 深度针孔反投影、深度跳变边缘滤除、静态 EDT 新奇体素确认与动态前景掩码 |
| `localizer.py` | V2-M3 | 轮速里程计系统漂移模拟 + `Splat-Loc` 可微渲染 Huber 光度/深度残差反向传播位姿纠偏 |
| `dynamic_obstacles.py` | V3 | 4D 巡航移动 AGV 集群（精确位置 `p(t)`、速度 `v(t)` 与实时 3D 高斯更新） |
| `planner.py` | V1 / V2 | ESDF 引导 8 邻域 `A*`、占据栅格预过滤精确椭圆视线剪枝、三次样条平滑与加速度受限速度规划 |
| `mppi_controller.py` | V3 | 纯 PyTorch CUDA 并行 Smooth-MPPI（`K=1024, H=32` 前瞻 `1.28 s`），GPU ESDF 查表 + 4D 动态预测避障 |
| `controller.py` | V1–V3 | 差速小车运动学（含延迟/限幅）、离散 LQR / Pure Pursuit、速度感知 **2D 椭圆 `CBF-QP` 安全滤波器** |
| `vla_planner.py` | M4-2 / M4-3 | 轻量 VLA 规划器（支持 `mock` / `local_hf` / `openai_compat`）、Route A 中英文语义子目标图、严格 JSON 解析与巡航防卡死保底 |
| `async_vla_runtime.py` | M4-2 | 异步快慢双系统运行时（`sim_delayed` / `threaded`）、延迟轨迹刚体重锚定与三态 Fail-Safe Watchdog |
| `v4_closed_loop.py` | M4-2 / M4-3 | V4 闭环主入口：单回合调试、幻觉 VLA 安全消融（`--cbf-ablation`）、蒙特卡洛压测与实时看板输出 |
| `collect_expert_data.py` | M4-3 | 自动化 `A* + GPU-MPPI + CBF-QP` 专家与 DAgger R1 纠偏图文-航点数据集采集器（防回合泄漏切分） |
| `remote_4090/` | M4-1 / M4-3 | 云端一键复现工具箱：Colab Pro 消融 Notebook（`colab_m4_pipeline.ipynb`）、真实 `.ply` Sim-to-Real Notebook（`colab_m4_real_ply.ipynb`）、LoRA 训练脚本（`train_vla_lora.py`）、单卡 4090 全自动脚本（`run_m4_pipeline.sh`） |
| `tests_v4.py` | V4 | 6 项端到端自动化单元测试套件（倾斜 `.ply` 对齐、统一渲染、语义拓扑、低速保底、Watchdog 状态机、采集防泄漏） |
| `visualizer.py` / `main.py` | V1–V4 | V3 主入口、4 联仪表盘、FPV RGB/深度关键帧与三联 GIF 动画导出 |

---

## 3. 快速上手与一键复现

### 3.1 环境安装与一键自检

```powershell
pip install -r requirements.txt
# （可选，Linux CUDA 环境下启用 50 万+ 高斯实时渲染）
# pip install gsplat

# 运行 V4 全量自动化测试（预期 6/6 PASS）
python -u tests_v4.py
```

### 3.2 本地快速体验（V3 经典规控 & V4 快慢系统）

1. **V3 4D 移动动态障碍物下 `GPU-MPPI + CBF-QP` 闭环（含三联动图）**：
   ```powershell
   python main.py --scene warehouse --controller mppi --dynamic-obstacles --disturbance --animate
   ```
2. **V3 全栈压测（M2 未知障碍发现 + M3 `Splat-Loc` 纠偏 + 4D 移动 AGV）**：
   ```powershell
   python main.py --scene warehouse --unmapped-count 2 --disturbance --odom-drift --splat-loc --animate
   ```
3. **V4 噪声/幻觉 VLA 严格单变量安全消融（`CBF OFF` vs `LQR+CBF` vs `MPPI+CBF`）**：
   ```powershell
   python v4_closed_loop.py --cbf-ablation
   ```
4. **V4 异步快慢系统蒙特卡洛压测（本地 Mock VLA，3 回合 `100%` 成功 / `0` 碰撞）**：
   ```powershell
   python v4_closed_loop.py --vla-backend mock --scene warehouse --dynamic-obstacles --async-mode sim_delayed --sim-latency 0.6 --monte-carlo 3
   ```
5. **加载真实 3DGS `.ply` 点云并自动地面拉平 + 尺度标定**：
   ```powershell
   python main.py --ply path\to\playroom.ply --auto-scale --controller mppi --animate
   ```

### 3.3 云端一键复现（Google Colab Pro L4 / 远程 Linux RTX 4090）

- **Colab 一键运行 M4-3 合成消融全流程**（专家采集 → 3B LoRA SFT → DAgger R1 → 4 组蒙特卡洛单变量消融 + Drive 持久化 + 自动释放 GPU）：
  - 直接在 Colab 打开 [`remote_4090/colab_m4_pipeline.ipynb`](https://colab.research.google.com/github/f1845232372-lab/3dgs-rover-planning-control/blob/main/remote_4090/colab_m4_pipeline.ipynb)
- **Colab 一键运行 M4-1 真实 503k–950k `.ply` 实拍导航与零样本 Sim-to-Real 对比**（支持 `playroom` / `drjohnson` / `room` 下拉切换，约 5 分钟完成）：
  - 直接在 Colab 打开 [`remote_4090/colab_m4_real_ply.ipynb`](https://colab.research.google.com/github/f1845232372-lab/3dgs-rover-planning-control/blob/main/remote_4090/colab_m4_real_ply.ipynb)
- **本地/远程 Linux RTX 4090 单命令全自动运行**：
  ```bash
  GPU_ID=0 MODEL_ID=Qwen/Qwen2.5-VL-3B-Instruct bash remote_4090/run_m4_pipeline.sh
  ```

---

## 4. 建议阅读与学习路线

1. **看成果与系统全貌**：先阅读 [`docs/V4_EXPERIMENTAL_REPORT.md`](docs/V4_EXPERIMENTAL_REPORT.md)，理解快慢双系统如何用确定性底层兜住大模型的不确定性。
2. **理解 3DGS 几何与控制底座（V1–V3）**：依次阅读 `gaussian_scene.py`（3D 协方差 → 2D 椭圆投影与 RANSAC 对齐）→ `planner.py`（ESDF A\* 与样条时间参数化）→ `controller.py` & `mppi_controller.py`（GPU-MPPI 与速度感知 CBF-QP）。
3. **理解端到端 VLA 慢系统与异步运行时（V4）**：阅读 `vla_planner.py`（Route A 子目标图与 JSON 约束）→ `async_vla_runtime.py`（延迟重锚定与三态 Watchdog）→ `collect_expert_data.py` & `remote_4090/train_vla_lora.py`（自动化专家采集、LoRA SFT 与 DAgger 迭代）。

---

## 5. 下一步演进方向（V5 展望）

- **更复杂多房间实拍场景**：扩展至 `drjohnson.ply`（~95 万高斯、多房间穿门）或手机 Luma/Polycam 自拍实验室点云，验证长程多房间 Sim-to-Real。
- **干净数据再刷一轮 DAgger**：基于 `77a06bf` 无假墙、无 `YIELD` 误标的数据管线迭代训练 3B DAgger，将高难三隔墙迷宫 `CBF ON` 成功率由 `25%` 推向 `75%+`。
- **ROS 2 实体小车部署接口**：封装 `/odom` + `/camera/rgb` → `/cmd_vel` 实时节点，衔接物理机器人硬件落地。
