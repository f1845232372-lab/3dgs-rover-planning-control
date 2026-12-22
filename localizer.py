"""M3: Minimal Splat-Loc differentiable 3DGS pose refinement & wheel-odometry drift model.

Provides two lightweight, zero-compilation components:
1. `WheelOdometrySimulator`: Integrates wheel velocity / yaw-rate with realistic
   scale error, gyro bias, and random walk noise so open-loop dead reckoning drifts
   significantly over a 20+ m warehouse traversal.
2. `SplatLocLocalizer`: Uses PyTorch autograd through the coarse-resolution
   differentiable 3DGS renderer (`TorchGaussianRenderer`) on the KNOWN static map to
   minimize Huber photometric (RGB) + geometric (Depth) residuals with respect to
   2D rover pose `[x, y, yaw]`, pulling the drifted odometry estimate back onto truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from gaussian_scene import GaussianScene
from renderer import CameraConfig, TorchGaussianRenderer


def _wrap_angle(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


@dataclass
class OdometryDriftConfig:
    """Realistic wheel-odometry systematic bias and stochastic noise."""

    v_scale_error: float = 0.045    # +4.5% wheel radius / slip scale bias
    v_bias: float = 0.015           # m/s constant longitudinal drift
    w_scale_error: float = 0.040    # +4.0% track-width / turn scale bias
    w_bias: float = 0.045           # rad/s yaw-gyro bias (~2.6 deg/s)
    v_noise_std: float = 0.015      # m/s per-step velocity noise
    w_noise_std: float = 0.025      # rad/s per-step yaw-rate noise
    seed: int = 2026


class WheelOdometrySimulator:
    """Dead-reckoning pose integrator with systematic wheel/gyro drift."""

    def __init__(self, init_state: np.ndarray, cfg: Optional[OdometryDriftConfig] = None) -> None:
        self.cfg = cfg if cfg is not None else OdometryDriftConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.state = np.asarray(init_state, dtype=np.float64).copy()
        self.raw_odom_state = self.state.copy()

    def propagate(self, v_act: float, w_act: float, dt: float) -> np.ndarray:
        """Advance estimated pose (and un-corrected pure odometry baseline) by dt."""
        c = self.cfg
        v_meas = v_act * (1.0 + c.v_scale_error) + (c.v_bias if abs(v_act) > 0.02 else 0.0)
        w_meas = w_act * (1.0 + c.w_scale_error) + c.w_bias
        v_meas += float(self.rng.normal(0.0, c.v_noise_std))
        w_meas += float(self.rng.normal(0.0, c.w_noise_std))

        # Propagate active estimate (which may be corrected periodically by Splat-Loc)
        th = self.state[2]
        self.state[0] += v_meas * np.cos(th) * dt
        self.state[1] += v_meas * np.sin(th) * dt
        self.state[2] = _wrap_angle(th + w_meas * dt)

        # Also track raw uncorrected odometry with identical measurements for diagnostics
        th_raw = self.raw_odom_state[2]
        self.raw_odom_state[0] += v_meas * np.cos(th_raw) * dt
        self.raw_odom_state[1] += v_meas * np.sin(th_raw) * dt
        self.raw_odom_state[2] = _wrap_angle(th_raw + w_meas * dt)

        return self.state.copy()

    def set_state(self, corrected_state: np.ndarray) -> None:
        """Apply visual localization correction while keeping heading wrapped."""
        self.state = np.asarray(corrected_state, dtype=np.float64).copy()
        self.state[2] = _wrap_angle(float(self.state[2]))


@dataclass
class SplatLocConfig:
    """Hyperparameters for differentiable 3DGS pose refinement (Splat-Loc)."""

    downsample: int = 4             # 192x144 -> 48x36 (exact block-center alignment)
    update_every: int = 8           # Run visual localization every 8 control steps (~3.1 Hz)
    num_iters: int = 6              # Gradient optimization steps per keyframe
    lr_xy: float = 0.032            # Translation step size (meters)
    lr_yaw: float = 0.022           # Heading step size (radians)
    w_rgb: float = 1.0              # Photometric Huber loss weight
    w_depth: float = 1.30           # Geometric depth Huber loss weight
    w_prior_xy: float = 0.03        # Weak odometry translation trust prior
    w_prior_yaw: float = 0.04       # Weak odometry heading trust prior
    huber_rgb: float = 0.08         # Robust threshold (ignores unmapped M2 obstacles)
    huber_depth: float = 0.20       # Robust depth threshold (meters)
    min_alpha: float = 0.65         # Foreground opacity mask for reliable depth/RGB
    max_depth: float = 6.5          # Ignore far background pixels
    loc_z_far: float = 7.5          # Localizer frustum far plane (cuts distant splat cost ~2x)
    loc_chunk_size: int = 512       # Larger chunk on small 48x36 grid cuts kernel launches
    max_depth_grad: float = 0.30    # Mask out sharp occlusion edges (median vs expected)
    occluder_depth_thresh: float = 0.50  # Drop foreground dynamic/unmapped occluders (>0.5m closer than static map)
    max_corr_xy: float = 0.10       # Per-update trust-region clamp on translation (m)
    max_corr_yaw: float = 0.10      # Per-update trust-region clamp on yaw (rad)
    min_valid_pixels: int = 90      # Skip update if view is mostly sky/occluded
    renderer_backend: str = "auto"  # "auto" | "gsplat" | "torch"


class SplatLocLocalizer:
    """Online 2D pose refinement via PyTorch autograd through a 3DGS renderer."""

    def __init__(
        self,
        known_static_scene: GaussianScene,
        full_cam_cfg: CameraConfig,
        cfg: Optional[SplatLocConfig] = None,
        device: Optional[str] = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else SplatLocConfig()
        ds = self.cfg.downsample
        if full_cam_cfg.width % ds != 0 or full_cam_cfg.height % ds != 0:
            raise ValueError(
                f"Camera resolution {full_cam_cfg.width}x{full_cam_cfg.height} must be divisible by downsample={ds}."
            )

        coarse_cam = CameraConfig(
            width=full_cam_cfg.width // ds,
            height=full_cam_cfg.height // ds,
            fov_x_deg=full_cam_cfg.fov_x_deg,
            cam_height=full_cam_cfg.cam_height,
            z_near=full_cam_cfg.z_near,
            z_far=min(full_cam_cfg.z_far, self.cfg.loc_z_far),
            bg_color=full_cam_cfg.bg_color,
            chunk_size=self.cfg.loc_chunk_size,
        )
        # Render strictly against the KNOWN static map (no god's-eye knowledge of unmapped crates)
        from gsplat_renderer import GSplatRenderer

        self.renderer = GSplatRenderer(
            known_static_scene,
            cam_cfg=coarse_cam,
            device=device,
            backend=self.cfg.renderer_backend,
        )
        self.device = self.renderer.device
        self.num_updates = 0
        self.num_accepted = 0

    def _prepare_observation(
        self,
        obs_rgb_np: np.ndarray,
        obs_depth_np: np.ndarray,
        obs_alpha_np: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Downsample full-res observation to coarse grid with exact pixel-center alignment."""
        ds = self.cfg.downsample
        h_c = obs_rgb_np.shape[0] // ds
        w_c = obs_rgb_np.shape[1] // ds
        mid = ds // 2

        # Block-average RGB for exact center-aligned anti-aliased photometric target
        rgb_c_np = obs_rgb_np.reshape(h_c, ds, w_c, ds, 3).mean(axis=(1, 3))
        if ds % 2 == 0:
            # Inner 2x2 block shares the exact same sub-pixel center as the ds x ds RGB block
            lo = ds // 2 - 1
            hi = ds // 2 + 1
            dep_blk = obs_depth_np.reshape(h_c, ds, w_c, ds)[:, lo:hi, :, lo:hi]
            alp_blk = obs_alpha_np.reshape(h_c, ds, w_c, ds)[:, lo:hi, :, lo:hi]
            dep_c_np = dep_blk.mean(axis=(1, 3))
            alp_c_np = alp_blk.min(axis=(1, 3))
            inner_spread = dep_blk.max(axis=(1, 3)) - dep_blk.min(axis=(1, 3))
        else:
            mid = ds // 2
            dep_c_np = obs_depth_np[mid::ds, mid::ds]
            alp_c_np = obs_alpha_np[mid::ds, mid::ds]
            inner_spread = np.zeros_like(dep_c_np)

        # Compute depth jump mask at coarse resolution so expected-vs-median edges are excluded
        grad_x = np.abs(np.diff(dep_c_np, axis=1, prepend=dep_c_np[:, :1]))
        grad_y = np.abs(np.diff(dep_c_np, axis=0, prepend=dep_c_np[:1, :]))
        edge_ok = (
            (grad_x < self.cfg.max_depth_grad)
            & (grad_y < self.cfg.max_depth_grad)
            & (inner_spread < self.cfg.max_depth_grad)
        )

        valid_rgb_np = (alp_c_np >= self.cfg.min_alpha) & edge_ok
        valid_dep_np = valid_rgb_np & (dep_c_np > self.renderer.cfg.z_near + 0.08) & (dep_c_np < self.cfg.max_depth)

        obs_rgb = torch.from_numpy(rgb_c_np.astype(np.float32)).to(self.device)
        obs_dep = torch.from_numpy(dep_c_np.astype(np.float32)).to(self.device)
        mask_rgb = torch.from_numpy(valid_rgb_np).to(self.device)
        mask_dep = torch.from_numpy(valid_dep_np).to(self.device)
        return obs_rgb, obs_dep, mask_rgb, mask_dep

    def _compute_loss(
        self,
        pose_xy: torch.Tensor,
        pose_yaw: torch.Tensor,
        prior_xy: torch.Tensor,
        prior_yaw: torch.Tensor,
        obs_rgb: torch.Tensor,
        obs_dep: torch.Tensor,
        mask_rgb: torch.Tensor,
        mask_dep: torch.Tensor,
    ) -> Tuple[torch.Tensor, float]:
        pose_t = torch.stack([pose_xy[0], pose_xy[1], pose_yaw])
        pred_rgb, pred_dep, pred_alp = self.renderer.render(pose_t, use_median_depth=False)

        m_rgb = mask_rgb & (pred_alp >= self.cfg.min_alpha)
        m_dep = mask_dep & (pred_alp >= self.cfg.min_alpha)

        if int(m_dep.sum().item()) < self.cfg.min_valid_pixels:
            # Degenerate view (e.g. facing blank sky): fall back softly to prior
            dummy = 0.0 * (pose_xy.sum() + pose_yaw)
            return dummy, float("inf")

        rgb_loss = F.huber_loss(pred_rgb[m_rgb], obs_rgb[m_rgb], delta=self.cfg.huber_rgb)
        dep_loss = F.huber_loss(pred_dep[m_dep], obs_dep[m_dep], delta=self.cfg.huber_depth)

        # Weak odometry prior keeps optimization well-posed along featureless corridors
        d_xy = pose_xy - prior_xy
        d_yaw = torch.atan2(torch.sin(pose_yaw - prior_yaw), torch.cos(pose_yaw - prior_yaw))
        prior_loss = self.cfg.w_prior_xy * torch.sum(d_xy * d_xy) + self.cfg.w_prior_yaw * (d_yaw * d_yaw)

        total = self.cfg.w_rgb * rgb_loss + self.cfg.w_depth * dep_loss + prior_loss
        data_term = float((self.cfg.w_rgb * rgb_loss + self.cfg.w_depth * dep_loss).detach().item())
        return total, data_term

    def refine_pose(
        self,
        est_state: np.ndarray,
        obs_rgb_np: np.ndarray,
        obs_depth_np: np.ndarray,
        obs_alpha_np: np.ndarray,
    ) -> Tuple[np.ndarray, bool, float, float]:
        """Optimize `[x, y, yaw]` via differentiable 3DGS rendering against live FPV frame.

        Returns:
            refined_state: (3,) float64 refined pose (or input `est_state` if rejected).
            accepted: Whether the optimization strictly reduced the photometric+depth residual.
            init_loss: Initial data residual before optimization.
            final_loss: Final data residual at accepted pose.
        """
        self.num_updates += 1
        obs_rgb, obs_dep, mask_rgb, mask_dep = self._prepare_observation(obs_rgb_np, obs_depth_np, obs_alpha_np)
        if int(mask_dep.sum().item()) < self.cfg.min_valid_pixels:
            return est_state.copy(), False, float("inf"), float("inf")

        prior_xy = torch.tensor(est_state[:2], dtype=torch.float32, device=self.device)
        prior_yaw = torch.tensor(float(est_state[2]), dtype=torch.float32, device=self.device)

        # Dynamic-SLAM foreground occluder rejection: mask out pixels that sit much closer
        # than the known static 3DGS map (e.g. moving AGVs or unmapped foreground crates)
        with torch.no_grad():
            init_pose_t = torch.stack([prior_xy[0], prior_xy[1], prior_yaw])
            _, init_pred_dep, init_pred_alp = self.renderer.render(init_pose_t, use_median_depth=False)
            inlier_static = (init_pred_alp < self.cfg.min_alpha) | (
                (obs_dep >= init_pred_dep - self.cfg.occluder_depth_thresh)
                & (torch.abs(obs_dep - init_pred_dep) <= 0.85)
            )
            mask_rgb = mask_rgb & inlier_static
            mask_dep = mask_dep & inlier_static
            if int(mask_dep.sum().item()) < self.cfg.min_valid_pixels:
                return est_state.copy(), False, float("inf"), float("inf")

        pose_xy = prior_xy.clone().detach().requires_grad_(True)
        pose_yaw = prior_yaw.clone().detach().requires_grad_(True)

        optimizer = torch.optim.Adam(
            [
                {"params": [pose_xy], "lr": self.cfg.lr_xy},
                {"params": [pose_yaw], "lr": self.cfg.lr_yaw},
            ],
            betas=(0.5, 0.9),
        )

        best_data_loss = float("inf")
        best_pose = est_state.copy()
        init_data_loss = float("inf")

        for it in range(self.cfg.num_iters):
            optimizer.zero_grad(set_to_none=True)
            total_loss, data_loss = self._compute_loss(
                pose_xy, pose_yaw, prior_xy, prior_yaw, obs_rgb, obs_dep, mask_rgb, mask_dep
            )
            if not np.isfinite(data_loss):
                break
            if it == 0:
                init_data_loss = data_loss
            if data_loss < best_data_loss:
                best_data_loss = data_loss
                best_pose = np.array(
                    [float(pose_xy[0].item()), float(pose_xy[1].item()), _wrap_angle(float(pose_yaw.item()))],
                    dtype=np.float64,
                )

            total_loss.backward()
            # Guard against huge gradients near splat boundaries
            torch.nn.utils.clip_grad_norm_([pose_xy, pose_yaw], max_norm=5.0)
            optimizer.step()

            # Trust-region clamp relative to prior pose
            with torch.no_grad():
                delta_xy = pose_xy - prior_xy
                norm_xy = torch.linalg.norm(delta_xy)
                if float(norm_xy.item()) > self.cfg.max_corr_xy:
                    pose_xy.copy_(prior_xy + delta_xy * (self.cfg.max_corr_xy / (norm_xy + 1e-8)))
                dyaw = torch.atan2(torch.sin(pose_yaw - prior_yaw), torch.cos(pose_yaw - prior_yaw))
                dyaw_clamped = torch.clamp(dyaw, -self.cfg.max_corr_yaw, self.cfg.max_corr_yaw)
                pose_yaw.copy_(prior_yaw + dyaw_clamped)

        # Evaluate final post-step iterate too
        with torch.no_grad():
            _, final_data = self._compute_loss(
                pose_xy, pose_yaw, prior_xy, prior_yaw, obs_rgb, obs_dep, mask_rgb, mask_dep
            )
            if final_data < best_data_loss:
                best_data_loss = final_data
                best_pose = np.array(
                    [float(pose_xy[0].item()), float(pose_xy[1].item()), _wrap_angle(float(pose_yaw.item()))],
                    dtype=np.float64,
                )

        if np.isfinite(init_data_loss) and best_data_loss < init_data_loss * 0.995:
            self.num_accepted += 1
            return best_pose, True, init_data_loss, best_data_loss
        return est_state.copy(), False, init_data_loss, best_data_loss
