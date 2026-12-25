# V4 项目状态与接续说明（V4 全部里程碑已完成 ✅）

> **当前状态（2026-12-25）**：**V4（M4-1 + M4-2 + M4-3）全部三项核心里程碑已开发、消融验证并验收通过！**
> 完整技术总结、单变量消融表与真实 503k 高斯 `playroom.ply` 零样本 Sim-to-Real 实验结果见：[`docs/V4_EXPERIMENTAL_REPORT.md`](docs/V4_EXPERIMENTAL_REPORT.md) 与 [`README.md`](README.md)。

---

## 1. 当前项目基线
- **本地工作目录**：`D:\运控学习`（所有数据 `data/`、权重 `checkpoints/`、输出 `outputs/` 均留在 `D:\` 且已 `.gitignore`）
- **GitHub 仓库**：`https://github.com/f1845232372-lab/3dgs-rover-planning-control`（`main` 分支）
- **云端持久化算力**：Google Colab Pro **L4 (22.5 GB VRAM)** + Google Drive `/content/drive/MyDrive/3dgs_rover_v4/{data,checkpoints,outputs}`（`AUTO_DISCONNECT=True`）

### 已完成模块总览（V1 → V4）
| 文件 | 阶段 | 核心功能 |
| :--- | :---: | :--- |
| `gaussian_scene.py` | V1 / M4-1 | 合成 3DGS 与真实 `.ply` 解析、RANSAC 自动地面拉平、`calibrate_room_scale` 尺度标定、`find_navigable_start_goal` 地板支撑路由、2D 椭圆投影与 KD-Tree 距离 |
| `gsplat_renderer.py` | M4-1 | 统一 3DGS 渲染器：实拍大点数 `.ply`（>15k 高斯）原生 `gsplat` CUDA（503k 高斯 `255–446 FPS`），合成紧凑场景自动走抗飞点中值深度 PyTorch 渲染 |
| `renderer.py` / `perception.py` / `localizer.py` | V2 | 可微 EWA 渲染、FPV 深度未知障碍发现（M2）、`Splat-Loc` 可微位姿纠偏（M3） |
| `dynamic_obstacles.py` / `mppi_controller.py` | V3 | 4D 巡航移动 AGV + GPU 并行 Smooth-MPPI（`K=1024, H=32`, `~80 Hz`） |
| `planner.py` / `controller.py` | V1–V3 | ESDF A\*、视线剪枝、样条速度规划、LQR / Pure Pursuit 与速度感知 2D 椭圆 `CBF-QP` |
| `vla_planner.py` / `async_vla_runtime.py` / `v4_closed_loop.py` | M4-2 | 轻量 VLA 规划器（Route A 子目标图）、延迟重锚定、三态 Fail-Safe Watchdog、蒙特卡洛与安全消融 |
| `collect_expert_data.py` / `remote_4090/*` | M4-3 | 自动化专家/DAgger 采集、LoRA 训练、单变量消融汇总与 Colab 一键复现 Notebook |
| `tests_v4.py` | V4 | 6 项端到端自动化单元测试（**6/6 PASS**） |

---

## 2. 已验收核心实验结果摘要
1. **M4-3 合成仓库消融（Colab L4, `Qwen2.5-VL-3B`, Route A）**：
   - 离线 `val.jsonl (N=120)`：3B DAgger `ADE = 0.102 m` / `FDE = 0.183 m` / `Speed MAE = 0.001 m/s` / `JSON = 100%`（较无子目标 7B `ADE 0.351 m` 降 **3.4×**）。
   - 闭环蒙特卡洛（`8 eps/group`, `sim_delayed 0.80s`）：`Zero-Shot 0/8` → `SFT 1/8` → **`DAgger + CBF ON 2/8 (100% 零碰撞, WorstClr +0.0758 m)`** vs **`DAgger + CBF OFF 4/8 (100% 零碰撞, WorstClr +0.0284 m)`**（CBF 将最差安全裕度提升 **2.7×**）。
2. **M4-1 真实 503,447 高斯 `playroom.ply` + 零样本 Sim-to-Real（Colab L4, 原生 `gsplat` CUDA）**：
   - V3 `GPU-MPPI + CBF`：`Mean/Max CTE = 0.008 / 0.023 m`，`MinClr = +0.156 m`，`CBF = 0/79`，三联实拍动图 `docs/assets/playroom_v3_nav.gif`。
   - V4 单变量 Sim-to-Real：`Zero-Shot 3B` 失败（`timeout 64.0s`, `GoalErr 2.220 m`, `JSON 82%`, `WD Deg=30`）vs **`DAgger-VLA 3B LoRA（零真实微调）` 4.1 s 一次成功**（`Path 1.87 m`, `GoalErr 0.435 m`, `MinClr +0.156 m`, `0` 碰撞, `CBF = 0`, `JSON = 100%`, `69 Hz`, `gsplat 3.92 ms/frame`）。

---

## 3. 下一阶段（V5）可选演进方向
1. **多房间实拍场景扩展**：在 `remote_4090/colab_m4_real_ply.ipynb` 中切换 `REAL_SCENE = "drjohnson"`（~95 万高斯）或接入手机 Luma/Polycam 实拍 `.ply`。
2. **干净数据重训 DAgger**：基于 `77a06bf` 无假墙无 `YIELD` 误标数据再刷一轮 3B DAgger，拉升合成三隔墙迷宫 `CBF ON` 成功率。
3. **ROS 2 实体机器人接口封装**：将快慢双系统封装为标准 ROS 2 节点（`/odom` + `/camera/rgb` → `/cmd_vel`）。

---

## 4. 协作偏好提醒
- 回答保持**精炼、直击重点**；图表汇报按**严格单变量对照**整理，介绍曲线时标明准确颜色与图例英文原名。
- 所有本地数据、权重与中间产物统一留在 `D:\运控学习`，不要污染 `C:\`。
