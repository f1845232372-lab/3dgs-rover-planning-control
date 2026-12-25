"""M4-1: Unified high-throughput 3DGS renderer supporting 500k~1.5M+ real scenes.

Provides `GSplatRenderer`, a drop-in replacement for `TorchGaussianRenderer` with:
1. Native `gsplat` CUDA tile-based rasterization on Linux RTX 4090 (100+ FPS at 1M+ splats,
   full autograd differentiability w.r.t. camera pose `[x, y, yaw]` for M3 Splat-Loc).
2. Automatic seamless fallback to pure-PyTorch `TorchGaussianRenderer` on Windows / machines
   without compiled `gsplat` kernels, including automatic 3D voxel thinning guard to prevent
   6 GB Laptop GPU OOM when loading huge real-world `.ply` files locally.
3. On-demand high-resolution FPV RGB rendering (`render_vlm_rgb`) for the 0.5~1 Hz slow-system
   VLM/VLA planner without adding cost to the 25~80 Hz fast control/perception loop.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch

from gaussian_scene import (
    GaussianScene,
    rot_mat_to_quat,
    voxel_downsample_scene,
)
from renderer import CameraConfig, TorchGaussianRenderer


def has_gsplat() -> bool:
    """Return True if the `gsplat` CUDA rasterizer package is importable."""
    try:
        import gsplat  # noqa: F401
        return True
    except Exception:
        return False


def _sigma3_to_scales_quats(sigma3_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Decompose symmetric 3x3 covariance matrices into (scales, unit_quaternions)."""
    n = len(sigma3_np)
    if n == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 4), dtype=np.float32)

    eigvals, eigvecs = np.linalg.eigh(sigma3_np.astype(np.float64))
    eigvals = np.maximum(eigvals, 1e-8)
    scales = np.sqrt(eigvals).astype(np.float32)

    quats = np.empty((n, 4), dtype=np.float32)
    for i in range(n):
        R = eigvecs[i]
        # Ensure proper right-handed rotation matrix (det = +1)
        if np.linalg.det(R) < 0.0:
            R = R.copy()
            R[:, 0] = -R[:, 0]
        quats[i] = rot_mat_to_quat(R).astype(np.float32)
    return scales, quats


class GSplatRenderer:
    """Dual-backend (native `gsplat` CUDA / pure-PyTorch fallback) 3DGS FPV renderer."""

    def __init__(
        self,
        scene: GaussianScene,
        cam_cfg: Optional[CameraConfig] = None,
        device: Optional[str] = None,
        backend: str = "auto",
        min_opacity: float = 0.20,
        gsplat_min_gaussians: int = 15000,
        max_torch_gaussians: int = 35000,
        torch_voxel_size: float = 0.06,
    ) -> None:
        self.cfg = cam_cfg if cam_cfg is not None else CameraConfig()
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        backend = backend.lower().strip()
        if backend not in ("auto", "gsplat", "torch"):
            raise ValueError(f"Unsupported renderer backend: {backend!r} (expected 'auto', 'gsplat', or 'torch').")

        gsplat_ok = has_gsplat() and self.device.type == "cuda"
        if backend == "gsplat":
            if not gsplat_ok:
                raise RuntimeError(
                    "backend='gsplat' requested, but `gsplat` + CUDA is unavailable on this machine. "
                    "Use backend='auto' or install `gsplat` on Linux CUDA."
                )
            self.backend = "gsplat"
        elif backend == "torch":
            self.backend = "torch"
        else:
            # Prefer exact median-depth TorchGaussianRenderer for compact scenes so M2 depth
            # perception never hallucinates obstacles from gsplat's expected-depth (RGB+ED).
            # Automatically switch to native gsplat CUDA rasterization for large real .ply scenes.
            self.backend = "gsplat" if (gsplat_ok and len(scene.means) > gsplat_min_gaussians) else "torch"

        # Pinhole intrinsics (identical to TorchGaussianRenderer)
        w, h = self.cfg.width, self.cfg.height
        self.fx = float(0.5 * w / np.tan(0.5 * np.radians(self.cfg.fov_x_deg)))
        self.fy = self.fx
        self.cx = 0.5 * (w - 1.0)
        self.cy = 0.5 * (h - 1.0)

        self._torch_renderer: Optional[TorchGaussianRenderer] = None
        self._vlm_torch_cache: Optional[Tuple[int, int, TorchGaussianRenderer]] = None
        self.num_gaussians: int = 0

        if self.backend == "gsplat":
            keep = scene.opacities >= min_opacity
            means_np = scene.means[keep].astype(np.float32)
            scales_np = np.maximum(scene.scales[keep].astype(np.float32), 1e-5)
            quats_np = scene.rotations[keep].astype(np.float32)
            opac_np = np.clip(scene.opacities[keep].astype(np.float32), 0.0, 1.0)
            cols_np = np.clip(scene.colors[keep].astype(np.float32), 0.0, 1.0)

            self._static_means = torch.from_numpy(means_np).to(self.device)
            self._static_scales = torch.from_numpy(scales_np).to(self.device)
            self._static_quats = torch.from_numpy(quats_np).to(self.device)
            self._static_opacities = torch.from_numpy(opac_np).to(self.device)
            self._static_colors = torch.from_numpy(cols_np).to(self.device)

            self.means = self._static_means
            self.scales = self._static_scales
            self.quats = self._static_quats
            self.opacities = self._static_opacities
            self.colors = self._static_colors
            self.bg = torch.tensor(self.cfg.bg_color, dtype=torch.float32, device=self.device)
            self.num_gaussians = int(len(means_np))
        else:
            render_scene = scene
            if len(scene.means) > max_torch_gaussians:
                render_scene = voxel_downsample_scene(
                    scene,
                    voxel_size=torch_voxel_size,
                    min_opacity=max(min_opacity, 0.20),
                    max_gaussians=max_torch_gaussians,
                )
                print(
                    f"[GSplatRenderer] Torch fallback active on {self.device}: thinned "
                    f"{len(scene.means):,} -> {len(render_scene.means):,} Gaussians "
                    f"(voxel={torch_voxel_size:.2f}m) to stay within local VRAM."
                )
            self._torch_renderer = TorchGaussianRenderer(render_scene, cam_cfg=self.cfg, device=str(self.device))
            self.num_gaussians = int(self._torch_renderer._static_count)

    def set_dynamic_gaussians(
        self,
        means_np: np.ndarray,
        sigma3_np: np.ndarray,
        opac_np: np.ndarray,
        cols_np: np.ndarray,
    ) -> None:
        """Append or replace 4D moving Gaussian splats (identical API to TorchGaussianRenderer)."""
        if self.backend == "torch":
            assert self._torch_renderer is not None
            self._torch_renderer.set_dynamic_gaussians(means_np, sigma3_np, opac_np, cols_np)
            if self._vlm_torch_cache is not None:
                self._vlm_torch_cache[2].set_dynamic_gaussians(means_np, sigma3_np, opac_np, cols_np)
            return

        if len(means_np) == 0:
            self.means = self._static_means
            self.scales = self._static_scales
            self.quats = self._static_quats
            self.opacities = self._static_opacities
            self.colors = self._static_colors
            return

        d_scales, d_quats = _sigma3_to_scales_quats(sigma3_np)
        self.set_dynamic_gaussians_raw(means_np, d_scales, d_quats, opac_np, cols_np)

    def set_dynamic_gaussians_raw(
        self,
        means_np: np.ndarray,
        scales_np: np.ndarray,
        quats_np: np.ndarray,
        opac_np: np.ndarray,
        cols_np: np.ndarray,
    ) -> None:
        """Zero-eigendecomposition dynamic splat update for native `gsplat` mode."""
        if self.backend != "gsplat":
            # Build sigma3 for torch fallback
            from gaussian_scene import quats_to_rot_mats

            R3 = quats_to_rot_mats(quats_np.astype(np.float64))
            S_sq = scales_np.astype(np.float64) ** 2
            sigma3 = np.einsum("nij,nkj->nik", R3 * S_sq[:, None, :], R3).astype(np.float32)
            self.set_dynamic_gaussians(means_np, sigma3, opac_np, cols_np)
            return

        if len(means_np) == 0:
            self.means = self._static_means
            self.scales = self._static_scales
            self.quats = self._static_quats
            self.opacities = self._static_opacities
            self.colors = self._static_colors
            return

        d_m = torch.from_numpy(means_np.astype(np.float32)).to(self.device)
        d_s = torch.from_numpy(np.maximum(scales_np.astype(np.float32), 1e-5)).to(self.device)
        d_q = torch.from_numpy(quats_np.astype(np.float32)).to(self.device)
        d_o = torch.from_numpy(np.clip(opac_np.astype(np.float32), 0.0, 1.0)).to(self.device)
        d_c = torch.from_numpy(np.clip(cols_np.astype(np.float32), 0.0, 1.0)).to(self.device)

        self.means = torch.cat([self._static_means, d_m], dim=0)
        self.scales = torch.cat([self._static_scales, d_s], dim=0)
        self.quats = torch.cat([self._static_quats, d_q], dim=0)
        self.opacities = torch.cat([self._static_opacities, d_o], dim=0)
        self.colors = torch.cat([self._static_colors, d_c], dim=0)

    def _build_viewmat_and_K(
        self,
        pose_t: torch.Tensor,
        cam_z: float,
        width: int,
        height: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build differentiable OpenCV-convention world-to-camera matrix (1, 4, 4) & K (1, 3, 3)."""
        c = torch.cos(pose_t[2])
        s = torch.sin(pose_t[2])
        zero = torch.zeros_like(c)
        one = torch.ones_like(c)

        # Rows: X_cam=right, Y_cam=down, Z_cam=forward (matches TorchGaussianRenderer & gsplat)
        r0 = torch.stack([s, -c, zero])
        r1 = torch.stack([zero, zero, -one])
        r2 = torch.stack([c, s, zero])
        R_cw = torch.stack([r0, r1, r2], dim=0)  # (3, 3)

        cam_pos = torch.stack([pose_t[0], pose_t[1], torch.tensor(cam_z, dtype=torch.float32, device=self.device)])
        t_cw = -(R_cw @ cam_pos)  # (3,)

        top = torch.cat([R_cw, t_cw.unsqueeze(1)], dim=1)  # (3, 4)
        bot = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=self.device)
        viewmat = torch.cat([top, bot], dim=0).unsqueeze(0)  # (1, 4, 4)

        fx = float(0.5 * width / np.tan(0.5 * np.radians(self.cfg.fov_x_deg)))
        fy = fx
        cx = 0.5 * (width - 1.0)
        cy = 0.5 * (height - 1.0)
        K = torch.tensor(
            [[[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]],
            dtype=torch.float32,
            device=self.device,
        )
        return viewmat, K

    def _render_gsplat(
        self,
        pose_t: torch.Tensor,
        cam_z: float,
        width: int,
        height: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        import gsplat

        viewmat, K = self._build_viewmat_and_K(pose_t, cam_z, width, height)

        # gsplat >= 1.4 appends a depth channel to `backgrounds` internally under "RGB+ED",
        # so pass backgrounds=None and composite `self.bg` in differentiable PyTorch below.
        render_out, render_alphas, _ = gsplat.rasterization(
            means=self.means,
            quats=self.quats,
            scales=self.scales,
            opacities=self.opacities,
            colors=self.colors,
            viewmats=viewmat,
            Ks=K,
            width=width,
            height=height,
            near_plane=self.cfg.z_near,
            far_plane=self.cfg.z_far,
            render_mode="RGB+ED",
            backgrounds=None,
        )
        hit_alpha = torch.clamp(render_alphas[0, :, :, 0], 0.0, 1.0)
        rgb = torch.clamp(
            render_out[0, :, :, :3] + (1.0 - hit_alpha).unsqueeze(-1) * self.bg.view(1, 1, 3),
            0.0,
            1.0,
        )
        raw_depth = render_out[0, :, :, 3]
        depth = torch.where(
            hit_alpha > 0.35,
            raw_depth,
            torch.full_like(raw_depth, self.cfg.z_far),
        )
        return rgb, depth, hit_alpha

    def render(
        self,
        pose_xyyaw: torch.Tensor | np.ndarray,
        cam_z: Optional[float] = None,
        use_median_depth: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Render first-person RGB, depth, and opacity mask (differentiable w.r.t. pose)."""
        if self.backend == "torch":
            assert self._torch_renderer is not None
            return self._torch_renderer.render(pose_xyyaw, cam_z=cam_z, use_median_depth=use_median_depth)

        if not isinstance(pose_xyyaw, torch.Tensor):
            pose_t = torch.as_tensor(pose_xyyaw, dtype=torch.float32, device=self.device)
        else:
            pose_t = pose_xyyaw.to(device=self.device, dtype=torch.float32)

        z_mount = self.cfg.cam_height if cam_z is None else float(cam_z)
        return self._render_gsplat(pose_t, z_mount, self.cfg.width, self.cfg.height)

    @torch.no_grad()
    def render_numpy(
        self,
        pose_xyyaw: np.ndarray,
        cam_z: Optional[float] = None,
        use_median_depth: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Inference-only wrapper returning float32 NumPy arrays (RGB, depth, hit_alpha)."""
        rgb, depth, hit_alpha = self.render(pose_xyyaw, cam_z=cam_z, use_median_depth=use_median_depth)
        return rgb.cpu().numpy(), depth.cpu().numpy(), hit_alpha.cpu().numpy()

    @torch.no_grad()
    def render_vlm_rgb(
        self,
        pose_xyyaw: np.ndarray,
        width: int = 384,
        height: int = 288,
        cam_z: Optional[float] = None,
    ) -> np.ndarray:
        """Render a sharper uint8 RGB frame (H, W, 3) for the 0.5~1 Hz slow-system VLM/VLA."""
        z_mount = self.cfg.cam_height if cam_z is None else float(cam_z)
        if width == self.cfg.width and height == self.cfg.height:
            rgb, _, _ = self.render_numpy(pose_xyyaw, cam_z=z_mount, use_median_depth=False)
            return np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)

        if self.backend == "gsplat":
            pose_t = torch.as_tensor(pose_xyyaw, dtype=torch.float32, device=self.device)
            rgb, _, _ = self._render_gsplat(pose_t, z_mount, width, height)
            return np.clip(rgb.cpu().numpy() * 255.0, 0.0, 255.0).astype(np.uint8)

        # Torch fallback: share static GPU tensors without duplicating VRAM
        assert self._torch_renderer is not None
        if self._vlm_torch_cache is None or self._vlm_torch_cache[0] != width or self._vlm_torch_cache[1] != height:
            hi_cfg = CameraConfig(
                width=width,
                height=height,
                fov_x_deg=self.cfg.fov_x_deg,
                cam_height=self.cfg.cam_height,
                z_near=self.cfg.z_near,
                z_far=self.cfg.z_far,
                bg_color=self.cfg.bg_color,
                chunk_size=96,
            )
            hi_ren = object.__new__(TorchGaussianRenderer)
            hi_ren.cfg = hi_cfg
            hi_ren.device = self.device
            hi_ren._static_means = self._torch_renderer._static_means
            hi_ren._static_sigma3 = self._torch_renderer._static_sigma3
            hi_ren._static_opacities = self._torch_renderer._static_opacities
            hi_ren._static_colors = self._torch_renderer._static_colors
            hi_ren._static_count = self._torch_renderer._static_count
            hi_ren.means = self._torch_renderer.means
            hi_ren.sigma3 = self._torch_renderer.sigma3
            hi_ren.opacities = self._torch_renderer.opacities
            hi_ren.colors = self._torch_renderer.colors
            hi_ren.fx = float(0.5 * width / np.tan(0.5 * np.radians(hi_cfg.fov_x_deg)))
            hi_ren.fy = hi_ren.fx
            hi_ren.cx = 0.5 * (width - 1.0)
            hi_ren.cy = 0.5 * (height - 1.0)
            ys = torch.arange(height, dtype=torch.float32, device=self.device)
            xs = torch.arange(width, dtype=torch.float32, device=self.device)
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
            hi_ren.px = grid_x
            hi_ren.py = grid_y
            hi_ren.bg = self._torch_renderer.bg
            self._vlm_torch_cache = (width, height, hi_ren)

        hi_ren = self._vlm_torch_cache[2]
        # Keep dynamic Gaussian pointers synced with main renderer
        hi_ren.means = self._torch_renderer.means
        hi_ren.sigma3 = self._torch_renderer.sigma3
        hi_ren.opacities = self._torch_renderer.opacities
        hi_ren.colors = self._torch_renderer.colors
        rgb_np, _, _ = hi_ren.render_numpy(pose_xyyaw, cam_z=z_mount, use_median_depth=False)
        return np.clip(rgb_np * 255.0, 0.0, 255.0).astype(np.uint8)


def create_renderer(
    scene: GaussianScene,
    cam_cfg: Optional[CameraConfig] = None,
    device: Optional[str] = None,
    backend: str = "auto",
) -> GSplatRenderer:
    """Convenience factory returning a unified `GSplatRenderer`."""
    return GSplatRenderer(scene=scene, cam_cfg=cam_cfg, device=device, backend=backend)
