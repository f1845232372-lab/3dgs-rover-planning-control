# 3DGS 场景下 2D 地面小车规控入门项目（精简版 V1）

本项目是**方案 A（3DGS + 运控/规控）**的零编译入门工程，直接利用你当前 Python 环境（`numpy`、`scipy`、`matplotlib`）跑通完整的机器人规控闭环。

## 1. 核心架构与文件说明

| 文件 | 负责模块 | 核心知识点 |
| :--- | :--- | :--- |
| `gaussian_scene.py` | **3DGS 场景与碰撞建模** | 合成 3DGS 场景生成、标准 `.ply` 解析、高度切片与低不透明度去噪（Floater Pruning）、3D 协方差 `Σ = R S S^T R^T` 到 2D 椭圆投影、`KD-Tree` 加速与精确点到椭圆欧氏距离计算 |
| `planner.py` | **全局规划与时间参数化** | ESDF 引导的 8 邻域 `A*`、基于精确椭圆安全距离的视线剪枝（Shortcutting）、弧长三次样条平滑（`CubicSpline`）、受横向/纵向加速度限制的前向-后向速度规划 |
| `controller.py` | **机器人动力学与闭环控制** | 差速轮运动学模型（含一阶执行器延迟与限幅）、车体系误差状态离散 `LQR` 跟踪器、`Pure Pursuit` 对比基线、以及参考 *SAFER-Splat* 思想的 **2D 椭圆 `CBF-QP` 安全滤波器** |
| `visualizer.py` | **3D / 2D 联合可视化** | 3D 场景视角、2D 投影高斯椭圆与轨迹足迹、CTE/安全距离/控制量曲线导出，支持 GIF 动画 |
| `main.py` | **主入口与指标统计** | 串联整套规控闭环，输出规划耗时、平均/最大跟踪误差、最小安全距离与控制频率 |

---

## 2. 快速运行命令

默认场景运行（LQR + CBF-QP 安全滤波）：
```powershell
python main.py
```

### 推荐对比实验（非常适合直观学习算法差异）

1. **对比 `LQR` vs `Pure Pursuit` 跟踪误差**（加初始偏移以看清收敛过程）：
```powershell
python main.py --controller lqr --init-offset
python main.py --controller pure_pursuit --init-offset
```

2. **验证 `CBF-QP` 安全避障效果（核心亮点实验）**：
   在规划路径中间人为插入一个“全局地图未知的高斯障碍物”，对比开/关 CBF 的区别：
```powershell
python main.py --unmapped-obstacle
python main.py --unmapped-obstacle --no-cbf
```

3. **导出 2D 运动动画（GIF）或打开交互窗口**：
```powershell
python main.py --unmapped-obstacle --animate
python main.py --show
```

4. **加载真实 3DGS `.ply` 点云文件**：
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
