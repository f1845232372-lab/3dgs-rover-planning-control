"""V3: GPU-parallel Model Predictive Path Integral (MPPI) controller in pure PyTorch.

Evaluates K=1024 smooth candidate control trajectories over a lookahead horizon H=25
(1.0 s at dt=0.04 s) in parallel on CUDA/CPU:
1. Queries a precomputed 2D Signed Distance Field (ESDF) of the 3DGS static/perceived map
   in O(1) via vectorized `torch.nn.functional.grid_sample`.
2. Predicts 4D moving obstacles forward along the horizon `p(t + h*dt) = p(t) + v(t)*h*dt`
   to proactively yield, overtake, or curve smoothly around moving agents.
3. Combines tracking, lateral-grip comfort, smoothness, and collision-barrier costs via
   information-theoretic Softmax weighting to output `(v_cmd, omega_cmd)` and the predicted
   optimal rollout ribbon for visualization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
import torch.nn.functional as F

from controller import RoverConfig
from gaussian_scene import ObstacleEllipses2D, rasterize_occupancy_grid
from planner import ReferenceTrajectory


@dataclass
class MPPIConfig:
    """Hyperparameters for GPU-parallel Smooth-MPPI."""

    num_samples: int = 1024        # Parallel rollout batch size K
    horizon: int = 32              # Lookahead steps H (32 * 0.04s = 1.28s)
    dt: float = 0.04               # Control timestep (s)
    lambda_temp: float = 10.0      # Softmax temperature
    sigma_v: float = 0.42          # Linear velocity exploration std (m/s)
    sigma_w: float = 0.85          # Angular rate exploration std (rad/s)
    esdf_resolution: float = 0.05  # 2D static ESDF grid resolution (m)
    w_pos: float = 13.0            # Reference position tracking weight
    w_terminal: float = 3.0        # Extra terminal position weight multiplier
    w_yaw: float = 2.0             # Heading alignment weight
    w_vel: float = 1.2             # Forward speed tracking weight
    w_alat: float = 8.0            # Soft penalty above 0.85 m/s^2 lateral accel
    w_dv: float = 1.2              # Linear velocity smoothness weight
    w_dw: float = 0.45             # Angular velocity smoothness weight
    static_soft_margin: float = 0.22
    static_hard_margin: float = 0.05
    dyn_soft_margin: float = 0.68  # Proactive buffer around predicted moving obstacles
    dyn_hard_margin: float = 0.08
    seed: int = 2026


class GPU_MPPIController:
    """Zero-compilation PyTorch GPU-parallel MPPI controller for 2D ground rovers."""

    def __init__(
        self,
        rover_cfg: RoverConfig,
        obstacles: ObstacleEllipses2D,
        bounds: Tuple[float, float, float, float],
        cfg: Optional[MPPIConfig] = None,
        device: Optional[str] = None,
    ) -> None:
        self.rover_cfg = rover_cfg
        self.cfg = cfg if cfg is not None else MPPIConfig()
        self.bounds = bounds
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # Warm-started nominal control sequence U (H, 2) = [v, omega]
        self.U = torch.zeros((self.cfg.horizon, 2), dtype=torch.float32, device=self.device)
        self.rng_gen = torch.Generator(device=self.device)
        self.rng_gen.manual_seed(self.cfg.seed)

        # 3-tap temporal smoothing kernel for Smooth-MPPI correlated rollouts
        k_smooth = torch.tensor([0.25, 0.50, 0.25], dtype=torch.float32, device=self.device).view(1, 1, 3)
        self._smooth_kernel = k_smooth

        # Precompute horizon time offsets [dt, 2*dt, ..., H*dt]
        self._h_times = (
            torch.arange(1, self.cfg.horizon + 1, dtype=torch.float32, device=self.device) * self.cfg.dt
        )

        # Build initial 2D ESDF tensor on GPU
        self._esdf_tensor: torch.Tensor
        self._x_min = float(bounds[0])
        self._x_max = float(bounds[1])
        self._y_min = float(bounds[2])
        self._y_max = float(bounds[3])
        self.update_esdf(obstacles)

        self.last_pred_xy: Optional[np.ndarray] = None

    def update_esdf(self, obstacles: ObstacleEllipses2D) -> None:
        """Rasterize obstacles at fine resolution and upload exact signed clearance ESDF to GPU."""
        res = self.cfg.esdf_resolution
        occ_raw, xs, ys = rasterize_occupancy_grid(
            obstacles, bounds=self.bounds, resolution=res, robot_radius=0.0
        )
        # Signed distance to obstacle surface minus rover radius -> exact robot clearance
        if np.any(occ_raw):
            dist_out = distance_transform_edt(~occ_raw) * res
            dist_in = distance_transform_edt(occ_raw) * res
            signed_clr = (dist_out - dist_in) - self.rover_cfg.radius
        else:
            signed_clr = np.full(occ_raw.shape, 5.0, dtype=np.float64)

        self._x_min = float(xs[0])
        self._x_max = float(xs[-1])
        self._y_min = float(ys[0])
        self._y_max = float(ys[-1])
        # grid_sample expects (N=1, C=1, H=ny, W=nx)
        self._esdf_tensor = torch.from_numpy(signed_clr.astype(np.float32)).to(self.device).unsqueeze(0).unsqueeze(0)

    def reset(self) -> None:
        """Zero warm-start sequence (e.g. after a major online replan)."""
        self.U.zero_()

    def _sample_smooth_noise(self) -> torch.Tensor:
        """Generate temporally smooth Gaussian control perturbations (K, H, 2)."""
        K, H = self.cfg.num_samples, self.cfg.horizon
        eps = torch.randn((K, H, 2), generator=self.rng_gen, device=self.device, dtype=torch.float32)

        # Apply two passes of 3-tap 1D smoothing along horizon H for smooth drivable arcs
        # Reshape (K, H, 2) -> (2*K, 1, H)
        x = eps.permute(0, 2, 1).reshape(2 * K, 1, H)
        for _ in range(2):
            x = F.conv1d(F.pad(x, (1, 1), mode="replicate"), self._smooth_kernel)
        # Rescale to preserve marginal std (~0.52 attenuation after two 3-tap passes)
        x = x * 1.85
        eps_s = x.reshape(K, 2, H).permute(0, 2, 1)

        scale = torch.tensor([self.cfg.sigma_v, self.cfg.sigma_w], dtype=torch.float32, device=self.device)
        return eps_s * scale[None, None, :]

    def _query_esdf(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Bilinear GPU lookup of static signed clearance for arbitrary (K, H) coordinates."""
        gx = 2.0 * (x - self._x_min) / max(self._x_max - self._x_min, 1e-6) - 1.0
        gy = 2.0 * (y - self._y_min) / max(self._y_max - self._y_min, 1e-6) - 1.0
        # Penalize leaving map boundaries smoothly
        out_of_bounds = (gx < -1.0) | (gx > 1.0) | (gy < -1.0) | (gy > 1.0)
        grid = torch.stack([torch.clamp(gx, -1.0, 1.0), torch.clamp(gy, -1.0, 1.0)], dim=-1).unsqueeze(0)
        # grid shape: (1, K, H, 2) -> sampled shape: (1, 1, K, H) -> (K, H)
        clr = F.grid_sample(
            self._esdf_tensor, grid, mode="bilinear", padding_mode="border", align_corners=True
        ).squeeze(0).squeeze(0)
        return torch.where(out_of_bounds, torch.full_like(clr, -0.5), clr)

    @torch.no_grad()
    def compute_control(
        self,
        state: np.ndarray,
        v_act: float,
        omega_act: float,
        ref_traj: ReferenceTrajectory,
        start_idx: int,
        dyn_obs: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
        u_prev: Optional[Tuple[float, float]] = None,
    ) -> Tuple[float, float]:
        """Run K=1024 parallel GPU rollouts and return optimal `(v_cmd, omega_cmd)`."""
        c = self.cfg
        K, H = c.num_samples, c.horizon
        dt = c.dt
        tau = self.rover_cfg.actuator_tau
        alpha = dt / (tau + dt) if tau > 0.0 else 1.0

        # Extract H-step reference trajectory slice (clamping at final goal state)
        n_ref = len(ref_traj.t)
        idxs = np.minimum(start_idx + np.arange(1, H + 1), n_ref - 1)
        ref_x = torch.from_numpy(ref_traj.x[idxs].astype(np.float32)).to(self.device)       # (H,)
        ref_y = torch.from_numpy(ref_traj.y[idxs].astype(np.float32)).to(self.device)       # (H,)
        ref_th = torch.from_numpy(ref_traj.theta[idxs].astype(np.float32)).to(self.device)  # (H,)
        ref_v = torch.from_numpy(ref_traj.v[idxs].astype(np.float32)).to(self.device)       # (H,)
        ref_w = torch.from_numpy(ref_traj.omega[idxs].astype(np.float32)).to(self.device)   # (H,)

        # Blend nominal warm-start slightly toward reference feedforward to prevent stale drift
        ref_u = torch.stack([ref_v, ref_w], dim=-1)  # (H, 2)
        if float(torch.linalg.norm(self.U).item()) < 1e-4:
            self.U.copy_(ref_u)
        else:
            self.U.mul_(0.80).add_(ref_u, alpha=0.20)

        # Build K candidate control sequences
        eps = self._sample_smooth_noise()
        V = self.U.unsqueeze(0) + eps  # (K, H, 2)
        # Keep deterministic elites: [0] = warm-start U, [1] = pure reference, [2] = smooth brake
        V[0] = self.U
        V[1] = ref_u
        V[2] = 0.0

        V[:, :, 0].clamp_(self.rover_cfg.v_min, self.rover_cfg.v_max)
        V[:, :, 1].clamp_(-self.rover_cfg.omega_max, self.rover_cfg.omega_max)

        # Roll out differential-drive kinematics with actuator lag for all K samples in parallel
        x = torch.full((K,), float(state[0]), dtype=torch.float32, device=self.device)
        y = torch.full((K,), float(state[1]), dtype=torch.float32, device=self.device)
        th = torch.full((K,), float(state[2]), dtype=torch.float32, device=self.device)
        va = torch.full((K,), float(v_act), dtype=torch.float32, device=self.device)
        wa = torch.full((K,), float(omega_act), dtype=torch.float32, device=self.device)

        xs_list = []
        ys_list = []
        ths_list = []
        vas_list = []
        was_list = []

        for h in range(H):
            va = va + alpha * (V[:, h, 0] - va)
            wa = wa + alpha * (V[:, h, 1] - wa)
            th_mid = th + 0.5 * wa * dt
            x = x + va * torch.cos(th_mid) * dt
            y = y + va * torch.sin(th_mid) * dt
            th = th + wa * dt

            xs_list.append(x)
            ys_list.append(y)
            ths_list.append(th)
            vas_list.append(va)
            was_list.append(wa)

        X = torch.stack(xs_list, dim=1)    # (K, H)
        Y = torch.stack(ys_list, dim=1)    # (K, H)
        TH = torch.stack(ths_list, dim=1)  # (K, H)
        VA = torch.stack(vas_list, dim=1)  # (K, H)
        WA = torch.stack(was_list, dim=1)  # (K, H)

        # 1. Trajectory tracking cost (position + heading + speed)
        pos_err2 = (X - ref_x[None, :]) ** 2 + (Y - ref_y[None, :]) ** 2
        step_weights = torch.ones((H,), dtype=torch.float32, device=self.device)
        step_weights[-1] = c.w_terminal
        cost_track = torch.sum(pos_err2 * step_weights[None, :], dim=1) * c.w_pos
        cost_yaw = torch.sum(1.0 - torch.cos(TH - ref_th[None, :]), dim=1) * c.w_yaw
        cost_vel = torch.sum((VA - ref_v[None, :]) ** 2, dim=1) * c.w_vel

        # 2. Lateral acceleration comfort & control smoothness cost
        alat_excess = F.relu(torch.abs(VA * WA) - 0.85)
        cost_alat = torch.sum(alat_excess * alat_excess, dim=1) * c.w_alat

        if u_prev is not None:
            u0 = torch.tensor([float(u_prev[0]), float(u_prev[1])], dtype=torch.float32, device=self.device)
            V_prev = torch.cat([u0.view(1, 1, 2).expand(K, 1, 2), V[:, :-1, :]], dim=1)
        else:
            V_prev = torch.cat([V[:, :1, :], V[:, :-1, :]], dim=1)
        dV = V - V_prev
        cost_smooth = torch.sum(c.w_dv * dV[:, :, 0] ** 2 + c.w_dw * dV[:, :, 1] ** 2, dim=1)

        # 3. Static 3DGS ESDF obstacle barrier cost (O(1) GPU bilinear lookup)
        clr_static = self._query_esdf(X, Y)
        soft_pen_s = F.relu(c.static_soft_margin - clr_static)
        hard_pen_s = F.relu(c.static_hard_margin - clr_static)
        cost_static = torch.sum(
            35.0 * soft_pen_s * soft_pen_s
            + 900.0 * hard_pen_s * hard_pen_s
            + 180.0 * (clr_static < c.static_hard_margin).to(torch.float32),
            dim=1,
        )

        # 4. 4D Spatiotemporal dynamic moving obstacle avoidance cost
        cost_dyn = torch.zeros((K,), dtype=torch.float32, device=self.device)
        if dyn_obs is not None and len(dyn_obs[0]) > 0:
            d_pos = torch.from_numpy(dyn_obs[0].astype(np.float32)).to(self.device)  # (M, 2)
            d_vel = torch.from_numpy(dyn_obs[1].astype(np.float32)).to(self.device)  # (M, 2)
            d_rad = torch.from_numpy(dyn_obs[2].astype(np.float32)).to(self.device)  # (M,)

            # Constant-velocity linear prediction across horizon H: (1, H, M, 2)
            obs_fut = (
                d_pos[None, :, :] + self._h_times[:, None, None] * d_vel[None, :, :]
            ).unsqueeze(0)  # (1, H, M, 2)

            dx = X.unsqueeze(-1) - obs_fut[:, :, :, 0]  # (K, H, M)
            dy = Y.unsqueeze(-1) - obs_fut[:, :, :, 1]  # (K, H, M)
            dist = torch.sqrt(dx * dx + dy * dy + 1e-8)
            clr_dyn = dist - (self.rover_cfg.radius + d_rad[None, None, :])  # (K, H, M)

            soft_pen_d = F.relu(c.dyn_soft_margin - clr_dyn)
            hard_pen_d = F.relu(c.dyn_hard_margin - clr_dyn)
            cost_dyn = torch.sum(
                85.0 * soft_pen_d * soft_pen_d
                + 1600.0 * hard_pen_d * hard_pen_d
                + 320.0 * (clr_dyn < c.dyn_hard_margin).to(torch.float32),
                dim=(1, 2),
            )

        total_cost = cost_track + cost_yaw + cost_vel + cost_alat + cost_smooth + cost_static + cost_dyn

        # Information-theoretic MPPI Softmax weighting
        min_cost = torch.min(total_cost)
        weights = torch.softmax(-(total_cost - min_cost) / c.lambda_temp, dim=0)  # (K,)
        U_opt = torch.einsum("k,khd->hd", weights, V)  # (H, 2)
        U_opt[:, 0].clamp_(self.rover_cfg.v_min, self.rover_cfg.v_max)
        U_opt[:, 1].clamp_(-self.rover_cfg.omega_max, self.rover_cfg.omega_max)

        # Compute predicted optimal rollout ribbon for plotting / animation
        pred_x = torch.einsum("k,kh->h", weights, X)
        pred_y = torch.einsum("k,kh->h", weights, Y)
        self.last_pred_xy = torch.stack([pred_x, pred_y], dim=-1).cpu().numpy()

        v_cmd = float(U_opt[0, 0].item())
        w_cmd = float(U_opt[0, 1].item())

        # Receding-horizon warm-start shift
        self.U[:-1] = U_opt[1:]
        self.U[-1] = U_opt[-1]

        return v_cmd, w_cmd
