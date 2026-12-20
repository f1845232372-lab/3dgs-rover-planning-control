"""Pure-geometry 3DGS depth-map perception module (M2: vision-driven obstacle discovery).

Unprojects rendered first-person depth pixels into world coordinates without
neural networks, filters out floor/ceiling/flying-edge artifacts, compares
against the known static map to isolate genuinely unmapped obstacles, and
maintains a persistent 2D voxelized obstacle cluster for CBF-QP and replanning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from gaussian_scene import ObstacleEllipses2D, rasterize_occupancy_grid
from renderer import CameraConfig


@dataclass
class PerceptionConfig:
    """Parameters for depth-map unprojection and novel obstacle confirmation."""

    min_range: float = 0.45           # Minimum trusted depth (m)
    max_range: float = 2.65           # Effective obstacle perception range (m)
    z_min: float = 0.34               # Above floor-splat billboard lift, captures vertical obstacles
    z_max: float = 1.05               # Below overhead gantry beams (z = 1.40 m)
    min_hit_alpha: float = 0.72       # Ignore translucent Gaussian edge halos
    max_depth_jump: float = 0.18      # Reject depth-discontinuity edges (m)
    pixel_stride: int = 2             # Subsample stride for < 1 ms processing
    static_novelty_dist: float = 0.32 # Min distance (m) from known static obstacles
    voxel_size: float = 0.08          # 2D aggregation cell size (m)
    min_voxel_hits: int = 12          # Pixel hits needed to confirm an obstacle voxel
    obstacle_radius: float = 0.075    # Semi-axis radius of each confirmed obstacle disc (m)


class DepthObstacleMapper:
    """Online 2D mapper that discovers unmapped obstacles purely from FPV depth maps."""

    def __init__(
        self,
        cam_cfg: CameraConfig,
        static_obstacles: ObstacleEllipses2D,
        bounds: Tuple[float, float, float, float],
        cfg: Optional[PerceptionConfig] = None,
    ) -> None:
        self.cam_cfg = cam_cfg
        self.cfg = cfg if cfg is not None else PerceptionConfig()
        self.bounds = bounds

        # Precompute pinhole intrinsics & subsampled pixel coordinates
        w, h = cam_cfg.width, cam_cfg.height
        self.fx = float(0.5 * w / np.tan(0.5 * np.radians(cam_cfg.fov_x_deg)))
        self.fy = self.fx
        self.cx = 0.5 * (w - 1.0)
        self.cy = 0.5 * (h - 1.0)

        s = self.cfg.pixel_stride
        ys = np.arange(0, h, s, dtype=np.float64)
        xs = np.arange(0, w, s, dtype=np.float64)
        gy, gx = np.meshgrid(ys, xs, indexing="ij")
        self.u_norm = (gx - self.cx) / self.fx  # (Hs, Ws)
        self.v_norm = (gy - self.cy) / self.fy  # (Hs, Ws)

        # Precompute O(1) distance field to UNINFLATED known static obstacles
        self.grid_res = 0.08
        raw_static, self.grid_xs, self.grid_ys = rasterize_occupancy_grid(
            static_obstacles, bounds=bounds, resolution=self.grid_res, robot_radius=0.0
        )
        self.static_edt = distance_transform_edt(~raw_static) * self.grid_res

        # Persistent voxel table: (ix, iy) -> cumulative pixel hit count
        self.voxel_hits: Dict[Tuple[int, int], int] = {}
        self.confirmed_cells: Dict[Tuple[int, int], np.ndarray] = {}
        self._cached_ellipses = self._empty_ellipses()
        self._dirty = False

    @staticmethod
    def _empty_ellipses() -> ObstacleEllipses2D:
        return ObstacleEllipses2D(
            centers=np.empty((0, 2), dtype=np.float64),
            axes=np.empty((0, 2), dtype=np.float64),
            rot_mats=np.empty((0, 2, 2), dtype=np.float64),
            opacities=np.empty((0,), dtype=np.float64),
            colors=np.empty((0, 3), dtype=np.float64),
            bound_radii=np.empty((0,), dtype=np.float64),
            kdtree=None,
        )

    def update(
        self,
        pose_xyyaw: np.ndarray,
        depth_frame: np.ndarray,
        hit_alpha: np.ndarray,
        exclude_circles: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> int:
        """Process one FPV depth frame and return the count of newly confirmed obstacle cells."""
        s = self.cfg.pixel_stride
        d_sub = depth_frame[::s, ::s].astype(np.float64)
        a_sub = hit_alpha[::s, ::s].astype(np.float64)

        # Reject depth-discontinuity flying pixels using 4-neighbor gradient check
        valid = (
            (d_sub > self.cfg.min_range)
            & (d_sub < self.cfg.max_range)
            & (a_sub >= self.cfg.min_hit_alpha)
        )
        if not np.any(valid):
            return 0

        dh_r = np.abs(np.diff(d_sub, axis=1, prepend=d_sub[:, :1]))
        dh_l = np.abs(np.diff(d_sub, axis=1, append=d_sub[:, -1:]))
        dv_u = np.abs(np.diff(d_sub, axis=0, prepend=d_sub[:1, :]))
        dv_d = np.abs(np.diff(d_sub, axis=0, append=d_sub[-1:, :]))
        smooth = (
            (dh_r < self.cfg.max_depth_jump)
            & (dh_l < self.cfg.max_depth_jump)
            & (dv_u < self.cfg.max_depth_jump)
            & (dv_d < self.cfg.max_depth_jump)
        )
        valid &= smooth
        if not np.any(valid):
            return 0

        # 1. Back-project valid pixels to camera frame (X_cam=right, Y_cam=down, Z_cam=fwd)
        zc = d_sub[valid]
        xc = self.u_norm[valid] * zc
        yc = self.v_norm[valid] * zc
        p_cam = np.column_stack([xc, yc, zc])  # (P, 3)

        # 2. Transform to world frame: p_world = p_cam @ R_cw + cam_pos
        x, y, yaw = float(pose_xyyaw[0]), float(pose_xyyaw[1]), float(pose_xyyaw[2])
        c, sn = np.cos(yaw), np.sin(yaw)
        R_cw = np.array(
            [
                [sn, -c, 0.0],
                [0.0, 0.0, -1.0],
                [c, sn, 0.0],
            ],
            dtype=np.float64,
        )
        cam_pos = np.array([x, y, self.cam_cfg.cam_height], dtype=np.float64)
        p_world = p_cam @ R_cw + cam_pos[None, :]

        # 3. Height-band filter (drops floor tiles and overhead gantry beams)
        in_band = (p_world[:, 2] >= self.cfg.z_min) & (p_world[:, 2] <= self.cfg.z_max)
        if not np.any(in_band):
            return 0
        pts_xy = p_world[in_band, :2]

        # Optionally exclude depth returns belonging to tracked moving dynamic obstacles
        if exclude_circles is not None and len(exclude_circles[0]) > 0:
            ex_c, ex_r = exclude_circles
            diff = pts_xy[:, None, :] - ex_c[None, :, :]
            d_ex = np.hypot(diff[:, :, 0], diff[:, :, 1])
            keep_static = np.all(d_ex > (ex_r[None, :] + 0.28), axis=1)
            pts_xy = pts_xy[keep_static]
            if len(pts_xy) == 0:
                return 0

        # 4. O(1) novelty check against known static obstacle distance field
        x_min, x_max, y_min, y_max = self.bounds
        in_bounds = (
            (pts_xy[:, 0] > x_min + 0.12)
            & (pts_xy[:, 0] < x_max - 0.12)
            & (pts_xy[:, 1] > y_min + 0.12)
            & (pts_xy[:, 1] < y_max - 0.12)
        )
        pts_xy = pts_xy[in_bounds]
        if len(pts_xy) == 0:
            return 0

        cols = np.clip(((pts_xy[:, 0] - x_min) / self.grid_res).astype(np.int64), 0, len(self.grid_xs) - 1)
        rows = np.clip(((pts_xy[:, 1] - y_min) / self.grid_res).astype(np.int64), 0, len(self.grid_ys) - 1)
        novel_mask = self.static_edt[rows, cols] >= self.cfg.static_novelty_dist
        novel_xy = pts_xy[novel_mask]
        if len(novel_xy) == 0:
            return 0

        # 5. Aggregate into persistent 2D voxels and confirm cells exceeding hit threshold
        vs = self.cfg.voxel_size
        q_xy = np.floor(novel_xy / vs).astype(np.int64)
        uniq_cells, counts = np.unique(q_xy, axis=0, return_counts=True)

        newly_confirmed = 0
        for (ix, iy), cnt in zip(uniq_cells, counts):
            key = (int(ix), int(iy))
            prev = self.voxel_hits.get(key, 0)
            total = prev + int(cnt)
            self.voxel_hits[key] = total
            if key not in self.confirmed_cells and total >= self.cfg.min_voxel_hits:
                self.confirmed_cells[key] = np.array([(ix + 0.5) * vs, (iy + 0.5) * vs], dtype=np.float64)
                newly_confirmed += 1
                self._dirty = True

        return newly_confirmed

    def get_perceived_obstacles(self) -> ObstacleEllipses2D:
        """Return confirmed perceived novel obstacles as an ObstacleEllipses2D object."""
        if not self.confirmed_cells:
            return self._cached_ellipses
        if not self._dirty:
            return self._cached_ellipses

        centers = np.asarray(list(self.confirmed_cells.values()), dtype=np.float64)
        m = len(centers)
        r = self.cfg.obstacle_radius
        eye2 = np.tile(np.eye(2, dtype=np.float64), (m, 1, 1))
        self._cached_ellipses = ObstacleEllipses2D(
            centers=centers,
            axes=np.full((m, 2), r, dtype=np.float64),
            rot_mats=eye2,
            opacities=np.full(m, 0.95, dtype=np.float64),
            colors=np.tile(np.array([[0.0, 0.78, 0.95]]), (m, 1)),
            bound_radii=np.full(m, r, dtype=np.float64),
            kdtree=cKDTree(centers),
        )
        self._dirty = False
        return self._cached_ellipses

    def trajectory_blocked(
        self,
        ref_x: np.ndarray,
        ref_y: np.ndarray,
        start_idx: int,
        robot_radius: float,
        margin: float = 0.08,
        horizon_steps: int = 80,
    ) -> bool:
        """Check whether newly confirmed perceived obstacles collide with upcoming reference path."""
        obs = self.get_perceived_obstacles()
        if len(obs.centers) == 0 or obs.kdtree is None:
            return False
        end_idx = min(len(ref_x), start_idx + horizon_steps)
        if start_idx >= end_idx:
            return False
        pts = np.column_stack([ref_x[start_idx:end_idx:2], ref_y[start_idx:end_idx:2]])
        dists, _ = obs.kdtree.query(pts, k=1)
        min_clr = float(np.min(dists)) - (self.cfg.obstacle_radius + robot_radius)
        return min_clr < margin
