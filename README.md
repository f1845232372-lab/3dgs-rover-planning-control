# 3DGS 场景下 2D 地面小车规控入门项目（V3：GPU 并行 MPPI + 4D 移动动态障碍避障）

本项目是**方案 A（3DGS + 运控/规控）**的零编译工程，基于 `numpy`、`scipy`、`matplotlib` 与 `PyTorch` 跑通完整的“3DGS/4D 场景渲染 + Splat-Loc 可微位姿纠偏 + FPV 深度未知障碍发现 + GPU 并行采样 MPPI / LQR + 速度感知 CBF-QP 安全滤波”闭环。

## 1. 核心架构与文件说明

| 文件 | 负责模块 | 核心知识点 |
| :--- | :--- | :--- |
| `gaussian_scene.py` | **3DGS 场景与碰撞建模** | 合成 3DGS 场景生成、标准 `.ply` 解析、高度切片与低不透明度去噪（Floater Pruning）、3D 协方差 `Σ = R S S^T R^T` 到 2D 椭圆投影、`KD-Tree` 加速与精确点到椭圆欧氏距离计算 |
| `renderer.py` | **3DGS 轻量可微渲染器** | 纯 PyTorch GPU 向量化 EWA Splatting：透视雅可比 `Σ_2d = J Σ_cam J^T + 0.3I`、视锥剪枝、深度排序与分块 α 混合，支持**可微期望深度**与抗飞点**中值表面深度**，对相机位姿可求导 |
| `perception.py` | **FPV 深度未知障碍感知（M2）** | 纯几何针孔反投影、深度跳变边缘滤除、基于静态地图 EDT 的新奇体素确认，将相机实时发现的未建图障碍动态注入 2D 碰撞地图 |
| `localizer.py` | **Splat-Loc 可微位姿纠偏（M3）** | 轮速里程计系统漂移模拟 + 基于 `48×36` 粗分辨率可微 3DGS 渲染的 Huber 光度/深度残差反向传播优化（PyTorch Autograd），实时对抗里程计累计漂移 |
| `dynamic_obstacles.py` | **4D 移动动态障碍物（V3）** | 仓库巡航移动 AGV 集群（精确位置 `p(t)` 与速度 `v(t)`），实时更新 3DGS 动态高斯球供 FPV 渲染，并供 MPPI / 动态 CBF 预测避让 |
| `mppi_controller.py` | **GPU 并行采样 MPPI（V3）** | 纯 PyTorch CUDA 并行滚动优化（`K=1024` 条平滑轨迹 × `1.28 s` 前瞻），O(1) GPU 静态 ESDF 双线性查表 + 4D 移动障碍时空预测避障 |
| `planner.py` | **全局规划与时间参数化** | ESDF 引导的 8 邻域 `A*`、占据栅格预过滤加速的精确椭圆视线剪枝（Shortcutting）、弧长三次样条平滑（`CubicSpline`）、受横向/纵向加速度限制的前向-后向速度规划 |
| `controller.py` | **机器人动力学与闭环控制** | 差速轮运动学模型（含一阶执行器延迟与限幅）、车体系误差状态离散 `LQR` 跟踪器、`Pure Pursuit` 对比基线、以及参考 *SAFER-Splat* 思想的 **2D 椭圆 `CBF-QP` 安全滤波器** |
| `visualizer.py` | **3D / 2D / FPV 可视化** | 3D 场景视角、2D 投影高斯椭圆与轨迹足迹、第一视角 RGB/深度关键帧（`fpv_keyframes.png`）、CTE/安全距离/控制量曲线及三联 GIF 动画 |
| `main.py` | **主入口与指标统计** | 串联整套规控与渲染闭环，支持跳过渲染（`--no-fpv`），输出规划耗时、渲染帧率、平均/最大跟踪误差、最小安全距离与控制频率 |

---

## 2. 快速运行命令

默认场景运行（`warehouse` 高难仓库迷宫 + LQR + CBF-QP + 第一视角渲染）：
```powershell
python main.py
```

### 推荐对比实验（非常适合直观学习算法差异）

1. **切换不同难度 3DGS 测试场（仓库迷宫 vs 简单院子）**：
```powershell
python main.py --scene warehouse
python main.py --scene courtyard
```

2. **M2 去上帝视角：单/多随机未知障碍 + 路面扰动压测（含三联动画导出）**：
```powershell
python main.py --scene warehouse --unmapped-count 3 --disturbance --animate
python main.py --scene warehouse --unmapped-count 3 --seed 12 --disturbance
python main.py --scene warehouse --unmapped-obstacle --no-cbf
```

3. **M3 里程计漂移对抗与 V2 全栈压测（纯漂移 vs Splat-Loc 纠偏 vs 全栈联合）**：
```powershell
python main.py --scene warehouse --odom-drift
python main.py --scene warehouse --odom-drift --splat-loc
python main.py --scene warehouse --unmapped-count 2 --disturbance --odom-drift --splat-loc --animate
```

4. **V3：4D 移动动态障碍物下正面对比 `LQR + CBF` vs `GPU MPPI + CBF`**：
```powershell
python main.py --scene warehouse --controller lqr --dynamic-obstacles --disturbance
python main.py --scene warehouse --controller mppi --dynamic-obstacles --disturbance --animate
```

5. **对比 `LQR` vs `Pure Pursuit` 跟踪误差**（加初始偏移以看清收敛过程）：
```powershell
python main.py --controller lqr --init-offset
python main.py --controller pure_pursuit --init-offset
```

4. **纯 CPU 快速运行或打开交互窗口**：
```powershell
python main.py --no-fpv
python main.py --show
```

5. **加载真实 3DGS `.ply` 点云文件**：
```powershell
python main.py --ply path\to\point_cloud.ply
```

---

## 3. 建议阅读与学习顺序

1. **先跑 `main.py` 看结果**：打开生成的 `outputs/simulation_summary.png`，对照 4 张子图理解规划与控制的耦合关系。
2. **精读 `gaussian_scene.py`**：重点看 `project_to_2d_obstacles()`（如何把 3D 高斯转成 2D 碰撞椭圆）和 `batch_distance_and_grad()`（如何求精确避障距离与梯度）。
3. **精读 `planner.py`**：重点看 `smooth_and_parameterize()` 中的弯道限速与加减速前后向扫描。
4. **精读 `controller.py`**：重点看 `LQRTracker` 中的误差状态线性化，以及 `GaussianCBFSafetyFilter` 为什么要用前置参考点 `p_front` 让 `(v, ω)` 同时具备避障调节能力。

---

## 4. 下一步进阶路线（可在此基础上继续迭代）

1. **动态障碍物与 4D 时空避障**：给 `extra_obs` 加上速度向量 `(vx, vy)`，在规划层或 MPC 中引入时间维度预测。
2. **GPU 并行采样 MPC（MPPI）**：利用本机已装好的 `PyTorch + CUDA`，把控制器升级为可同时预测多步碰撞代价的 GPU 并行 MPPI。
3. **接入 `gsplat` 第一视角渲染**：在 WSL2 环境下接入 `gsplat`，实时渲染小车行驶过程中看到的 3DGS 相机视角。
