"""Pure PyTorch differentiable 3D Gaussian Splatting (3DGS) first-person renderer.

Implements the core SIGGRAPH 2023 EWA splatting pipeline in vectorized PyTorch
without custom CUDA compilation so it runs out of the box on Windows + PyTorch:
1. Transforms 3D Gaussian centers and covariances from world space into a
   pinhole camera frame mounted on the rover.
2. Projects 3D covariances to 2D screen space via the perspective Jacobian
   Sigma_2d = J * Sigma_cam * J^T + 0.3 * I_2 (anti-aliasing low-pass filter).
3. Sorts visible Gaussians front-to-back and performs chunked volumetric
   alpha-blending to output both RGB and Depth maps, preserving full autograd
   differentiability with respect to camera pose [x, y, z, yaw].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch

from gaussian_scene import GaussianScene, quats_to_rot_mats


@dataclass
class CameraConfig:
    """Pinhole camera intrinsics and mounting offset on the rover."""

    width: int = 192
    height: int = 144
    fov_x_deg: float = 78.0
    cam_height: float = 0.40
    z_near: float = 0.32
    z_far: float = 14.0
    bg_color: Tuple[float, float, float] = (0.86, 0.92, 0.98)
    chunk_size: int = 256


class TorchGaussianRenderer:
    """Lightweight differentiable 3DGS renderer for rover first-person RGB + Depth."""

    def __init__(
        self,
        scene: GaussianScene,
        cam_cfg: Optional[CameraConfig] = None,
        device: Optional[str] = None,
    ) -> None:
        self.cfg = cam_cfg if cam_cfg is not None else CameraConfig()
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # Filter out low-opacity floater dust during rendering preload
        keep = scene.opacities >= 0.20
        means_np = scene.means[keep].astype(np.float32)
        scales_np = scene.scales[keep].astype(np.float64)
        rots_np = scene.rotations[keep].astype(np.float64)
        opac_np = scene.opacities[keep].astype(np.float32)
        cols_np = scene.colors[keep].astype(np.float32)

        # Precompute 3D world covariance Sigma3 = R * diag(s^2) * R^T once
        R3 = quats_to_rot_mats(rots_np)
        S_sq = scales_np * scales_np
        Sigma3_np = np.einsum("nij,nkj->nik", R3 * S_sq[:, None, :], R3).astype(np.float32)

        self.means = torch.from_numpy(means_np).to(self.device)         # (N, 3)
        self.sigma3 = torch.from_numpy(Sigma3_np).to(self.device)      # (N, 3, 3)
        self.opacities = torch.from_numpy(opac_np).to(self.device)     # (N,)
        self.colors = torch.from_numpy(cols_np).to(self.device)        # (N, 3)
        self._static_count = int(len(means_np))

        # Keep immutable static base references so 4D dynamic splats can update every frame
        self._static_means = self.means
        self._static_sigma3 = self.sigma3
        self._static_opacities = self.opacities
        self._static_colors = self.colors

        # Pinhole intrinsics
        w, h = self.cfg.width, self.cfg.height
        self.fx = float(0.5 * w / np.tan(0.5 * np.radians(self.cfg.fov_x_deg)))
        self.fy = self.fx
        self.cx = 0.5 * (w - 1.0)
        self.cy = 0.5 * (h - 1.0)

        # Precompute pixel coordinate grid (H, W)
        ys = torch.arange(h, dtype=torch.float32, device=self.device)
        xs = torch.arange(w, dtype=torch.float32, device=self.device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        self.px = grid_x  # (H, W)
        self.py = grid_y  # (H, W)

        self.bg = torch.tensor(self.cfg.bg_color, dtype=torch.float32, device=self.device)

    def set_dynamic_gaussians(
        self,
        means_np: np.ndarray,
        sigma3_np: np.ndarray,
        opac_np: np.ndarray,
        cols_np: np.ndarray,
    ) -> None:
        """Append or replace 4D moving Gaussian splats on GPU without rebuilding static tensors."""
        if len(means_np) == 0:
            self.means = self._static_means
            self.sigma3 = self._static_sigma3
            self.opacities = self._static_opacities
            self.colors = self._static_colors
            return
        d_m = torch.from_numpy(means_np.astype(np.float32)).to(self.device)
        d_s = torch.from_numpy(sigma3_np.astype(np.float32)).to(self.device)
        d_o = torch.from_numpy(opac_np.astype(np.float32)).to(self.device)
        d_c = torch.from_numpy(cols_np.astype(np.float32)).to(self.device)
        self.means = torch.cat([self._static_means, d_m], dim=0)
        self.sigma3 = torch.cat([self._static_sigma3, d_s], dim=0)
        self.opacities = torch.cat([self._static_opacities, d_o], dim=0)
        self.colors = torch.cat([self._static_colors, d_c], dim=0)

    def _camera_rotation_cw(self, yaw: torch.Tensor) -> torch.Tensor:
        """Build 3x3 world-to-camera rotation matrix R_cw (X_cam=right, Y_cam=down, Z_cam=fwd)."""
        c = torch.cos(yaw)
        s = torch.sin(yaw)
        zero = torch.zeros_like(c)
        one = torch.ones_like(c)
        # Rows are [right; down; forward] in world coordinates
        row0 = torch.stack([s, -c, zero])
        row1 = torch.stack([zero, zero, -one])
        row2 = torch.stack([c, s, zero])
        return torch.stack([row0, row1, row2], dim=0)

    def render(
        self,
        pose_xyyaw: torch.Tensor | np.ndarray,
        cam_z: Optional[float] = None,
        use_median_depth: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Render first-person RGB, normalized depth, and opacity mask at rover pose.

        Args:
            pose_xyyaw: (3,) tensor or array [x, y, yaw] in world frame.
            cam_z: Optional camera mount height in meters (defaults to cfg.cam_height).

        Returns:
            rgb: (H, W, 3) float32 tensor in [0, 1].
            depth: (H, W) float32 tensor in meters (`z_far` for sky/background).
            hit_alpha: (H, W) float32 cumulative foreground opacity in [0, 1].
        """
        if not isinstance(pose_xyyaw, torch.Tensor):
            pose_t = torch.as_tensor(pose_xyyaw, dtype=torch.float32, device=self.device)
        else:
            pose_t = pose_xyyaw.to(device=self.device, dtype=torch.float32)

        z_mount = self.cfg.cam_height if cam_z is None else float(cam_z)
        cam_pos = torch.stack([pose_t[0], pose_t[1], torch.tensor(z_mount, dtype=torch.float32, device=self.device)])
        R_cw = self._camera_rotation_cw(pose_t[2])  # (3, 3)

        # 1. Transform Gaussian centers into camera frame
        delta = self.means - cam_pos[None, :]  # (N, 3)
        p_cam = delta @ R_cw.T                 # (N, 3)
        xc, yc, zc = p_cam[:, 0], p_cam[:, 1], p_cam[:, 2]

        # Frustum depth + viewing cone cull (standard 3DGS guard prevents near-plane off-screen bloat)
        H, W = self.cfg.height, self.cfg.width
        tan_fovx = 0.5 * W / self.fx
        tan_fovy = 0.5 * H / self.fy
        in_front = (
            (zc > self.cfg.z_near)
            & (zc < self.cfg.z_far)
            & (torch.abs(xc) < 1.25 * tan_fovx * zc)
            & (torch.abs(yc) < 1.25 * tan_fovy * zc)
        )
        if not torch.any(in_front):
            rgb_empty = self.bg.view(1, 1, 3).expand(H, W, 3).clone()
            depth_empty = torch.full((H, W), self.cfg.z_far, dtype=torch.float32, device=self.device)
            alpha_empty = torch.zeros((H, W), dtype=torch.float32, device=self.device)
            return rgb_empty, depth_empty, alpha_empty

        xc = xc[in_front]
        yc = yc[in_front]
        zc = zc[in_front]
        sigma3_v = self.sigma3[in_front]
        opac_v = self.opacities[in_front]
        col_v = self.colors[in_front]

        # 2. Project 3D covariance -> 2D screen covariance via perspective Jacobian (3DGS Eq. 5)
        # Sigma_cam = R_cw @ Sigma_world @ R_cw^T
        sigma_cam = torch.matmul(R_cw.unsqueeze(0), torch.matmul(sigma3_v, R_cw.T.unsqueeze(0)))

        inv_z = 1.0 / zc
        inv_z2 = inv_z * inv_z
        zeros = torch.zeros_like(inv_z)

        # Clamp tangent coordinates inside EWA Jacobian (Section 5 stability)
        lim_x = 1.25 * tan_fovx
        lim_y = 1.25 * tan_fovy
        tx = torch.clamp(xc * inv_z, -lim_x, lim_x) * zc
        ty = torch.clamp(yc * inv_z, -lim_y, lim_y) * zc

        # Jacobian J (M, 2, 3)
        j_row0 = torch.stack([self.fx * inv_z, zeros, -self.fx * tx * inv_z2], dim=1)
        j_row1 = torch.stack([zeros, self.fy * inv_z, -self.fy * ty * inv_z2], dim=1)
        J = torch.stack([j_row0, j_row1], dim=1)  # (M, 2, 3)

        sigma2d = torch.bmm(J, torch.bmm(sigma_cam, J.transpose(1, 2)))  # (M, 2, 2)
        # Low-pass dilation (0.3 px^2) guarantees invertibility and anti-aliasing
        a = sigma2d[:, 0, 0] + 0.30
        b = 0.5 * (sigma2d[:, 0, 1] + sigma2d[:, 1, 0])
        c = sigma2d[:, 1, 1] + 0.30

        det = torch.clamp(a * c - b * b, min=1e-6)
        inv_det = 1.0 / det
        conic_a = c * inv_det
        conic_b = -b * inv_det
        conic_c = a * inv_det

        # Screen-space projected centers and 3-sigma bounding radius for frustum culling
        u = self.fx * xc * inv_z + self.cx
        v = self.fy * yc * inv_z + self.cy
        mid = 0.5 * (a + c)
        disc = torch.sqrt(torch.clamp(0.25 * (a - c) ** 2 + b * b, min=1e-8))
        max_eig = mid + disc
        rad_px = 3.2 * torch.sqrt(max_eig)

        on_screen = (u + rad_px >= 0.0) & (u - rad_px < W) & (v + rad_px >= 0.0) & (v - rad_px < H)
        if not torch.any(on_screen):
            rgb_empty = self.bg.view(1, 1, 3).expand(H, W, 3).clone()
            depth_empty = torch.full((H, W), self.cfg.z_far, dtype=torch.float32, device=self.device)
            alpha_empty = torch.zeros((H, W), dtype=torch.float32, device=self.device)
            return rgb_empty, depth_empty, alpha_empty

        u = u[on_screen]
        v = v[on_screen]
        zc = zc[on_screen]
        conic_a = conic_a[on_screen]
        conic_b = conic_b[on_screen]
        conic_c = conic_c[on_screen]
        opac_v = opac_v[on_screen]
        col_v = col_v[on_screen]

        # 3. Sort visible Gaussians front-to-back by camera depth
        order = torch.argsort(zc)
        u = u[order]
        v = v[order]
        zc = zc[order]
        conic_a = conic_a[order]
        conic_b = conic_b[order]
        conic_c = conic_c[order]
        opac_v = opac_v[order]
        col_v = col_v[order]

        # 4. Chunked volumetric alpha-blending (bounded VRAM, fast on GPU, autograd-safe)
        T_accum = torch.ones((H, W), dtype=torch.float32, device=self.device)
        rgb_accum = torch.zeros((H, W, 3), dtype=torch.float32, device=self.device)
        depth_accum = torch.zeros((H, W), dtype=torch.float32, device=self.device)
        depth_median = torch.zeros((H, W), dtype=torch.float32, device=self.device)

        px_flat = self.px.unsqueeze(0)  # (1, H, W)
        py_flat = self.py.unsqueeze(0)  # (1, H, W)
        ones_top = torch.ones((1, H, W), dtype=torch.float32, device=self.device)

        chunk = self.cfg.chunk_size
        n_vis = int(len(zc))
        for start in range(0, n_vis, chunk):
            end = min(start + chunk, n_vis)
            dx = px_flat - u[start:end, None, None]
            dy = py_flat - v[start:end, None, None]

            power = -0.5 * (
                conic_a[start:end, None, None] * dx * dx
                + 2.0 * conic_b[start:end, None, None] * dx * dy
                + conic_c[start:end, None, None] * dy * dy
            )
            # Zero out negligible far Gaussian tails (> ~4.2 sigma)
            valid = power > -9.0
            gauss_val = torch.where(valid, torch.exp(torch.clamp(power, max=0.0)), torch.zeros_like(power))
            alphas = torch.clamp(opac_v[start:end, None, None] * gauss_val, max=0.99)

            one_minus = 1.0 - alphas
            cum = torch.cumprod(one_minus, dim=0)
            T_local = torch.cat([ones_top, cum[:-1]], dim=0)
            weights = T_accum.unsqueeze(0) * T_local * alphas  # (C, H, W)

            rgb_accum = rgb_accum + torch.einsum("chw,cd->hwd", weights, col_v[start:end])
            if use_median_depth:
                # Median surface depth (first Gaussian where transmittance crosses 0.5)
                T_after_end = T_accum * cum[-1]
                need = (T_accum >= 0.5) & (T_after_end < 0.5)
                if torch.any(need):
                    below = (T_accum.unsqueeze(0) * cum) < 0.5
                    first_idx = below.to(torch.uint8).argmax(dim=0)
                    zc_chunk = zc[start:end]
                    depth_median = torch.where(need, zc_chunk[first_idx], depth_median)
                T_accum = T_after_end
            else:
                depth_accum = depth_accum + torch.einsum("chw,c->hw", weights, zc[start:end])
                T_accum = T_accum * cum[-1]

            # Avoid GPU-CPU sync stall on every chunk; only early-out periodically on huge scenes
            if n_vis > 512 and ((start // chunk) % 4 == 3) and float(T_accum.max().item()) < 1e-3:
                break

        hit_alpha = 1.0 - T_accum
        rgb = torch.clamp(rgb_accum + T_accum.unsqueeze(-1) * self.bg.view(1, 1, 3), 0.0, 1.0)
        if use_median_depth:
            depth = torch.where(
                hit_alpha >= 0.50,
                depth_median,
                torch.full_like(depth_median, self.cfg.z_far),
            )
        else:
            # Normalize expected surface depth where foreground opacity is significant
            depth = torch.where(
                hit_alpha > 0.35,
                depth_accum / torch.clamp(hit_alpha, min=1e-4),
                torch.full_like(depth_accum, self.cfg.z_far),
            )
        return rgb, depth, hit_alpha

    @torch.no_grad()
    def render_numpy(
        self,
        pose_xyyaw: np.ndarray,
        cam_z: Optional[float] = None,
        use_median_depth: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fast inference-only wrapper returning float32 NumPy arrays (RGB, depth, hit_alpha)."""
        rgb, depth, hit_alpha = self.render(pose_xyyaw, cam_z=cam_z, use_median_depth=use_median_depth)
        return rgb.cpu().numpy(), depth.cpu().numpy(), hit_alpha.cpu().numpy()
