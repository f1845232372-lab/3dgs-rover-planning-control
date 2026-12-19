"""3DGS scene representation, standard .ply parser, and 2D ground collision projection.

This module bridges 3D Gaussian Splatting (3DGS) primitives (position, scale,
quaternion rotation, opacity, color) to 2D ground rover planning & control:
1. Generates a synthetic indoor/courtyard 3DGS scene OR loads a real .ply file.
2. Filters out low-opacity floaters and out-of-height Gaussians (floor/ceiling).
3. Projects each 3D Gaussian covariance onto the XY ground plane as a 2D ellipse.
4. Provides exact 2D point-to-ellipse Euclidean clearance and occupancy grid rasterization.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree


@dataclass
class GaussianScene:
    """Container for 3D Gaussian Splatting primitives."""

    means: np.ndarray      # (N, 3) xyz centers in meters
    scales: np.ndarray     # (N, 3) standard deviations (sx, sy, sz) in meters
    rotations: np.ndarray  # (N, 4) unit quaternions (w, x, y, z)
    opacities: np.ndarray  # (N,) alpha values in [0, 1]
    colors: np.ndarray     # (N, 3) RGB in [0, 1]


@dataclass
class ObstacleEllipses2D:
    """2D projected Gaussian obstacle ellipses on the XY plane."""

    centers: np.ndarray       # (M, 2) ellipse centers (x, y)
    axes: np.ndarray          # (M, 2) semi-axes (e0, e1) scaled by n_sigma
    rot_mats: np.ndarray      # (M, 2, 2) columns are principal axes u0, u1
    opacities: np.ndarray     # (M,)
    colors: np.ndarray        # (M, 3)
    bound_radii: np.ndarray   # (M,) max(e0, e1) bounding circle radius for KD-Tree pruning
    kdtree: Optional[cKDTree]

    def query_clearance_and_grad(
        self,
        point: np.ndarray,
        robot_radius: float,
        search_margin: float = 2.0,
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """Compute minimum signed clearance (meters) from a 2D point to all ellipses.

        Clearance = Euclidean distance(point, closest_ellipse) - robot_radius.
        Positive means safe; negative means penetration/collision.

        Returns:
            min_clearance: scalar minimum clearance in meters.
            grad: (2,) unit outward gradient pointing away from the closest obstacle.
            active_indices: indices of ellipses within search_margin for safety filtering.
        """
        if len(self.centers) == 0 or self.kdtree is None:
            return float("inf"), np.zeros(2, dtype=np.float64), np.empty(0, dtype=np.int64)

        max_bound = float(np.max(self.bound_radii))
        candidates = self.kdtree.query_ball_point(point, r=max_bound + robot_radius + search_margin)
        if not candidates:
            # Fallback to single nearest center if everything is far away
            _, idx = self.kdtree.query(point, k=1)
            candidates = [int(idx)]

        idx_arr = np.asarray(candidates, dtype=np.int64)
        dists, grads = self.batch_distance_and_grad(point, idx_arr)
        clearances = dists - robot_radius

        best_pos = int(np.argmin(clearances))
        return float(clearances[best_pos]), grads[best_pos], idx_arr

    def segment_has_clearance(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        robot_radius: float,
        min_margin: float,
        step: float = 0.08,
    ) -> bool:
        """Fast check that every sample on segment p0->p1 has >= min_margin clearance."""
        if len(self.centers) == 0 or self.kdtree is None:
            return True

        seg_len = float(np.linalg.norm(p1 - p0))
        n_checks = max(2, int(np.ceil(seg_len / step)) + 1)
        alphas = np.linspace(0.0, 1.0, n_checks)[:, None]
        pts = p0[None, :] * (1.0 - alphas) + p1[None, :] * alphas

        mid = 0.5 * (p0 + p1)
        max_bound = float(np.max(self.bound_radii))
        query_r = 0.5 * seg_len + max_bound + robot_radius + min_margin + 0.05
        candidates = self.kdtree.query_ball_point(mid, r=query_r)
        if not candidates:
            return True

        cand = np.asarray(candidates, dtype=np.int64)
        c_sub = self.centers[cand]
        r_sub = self.bound_radii[cand] + robot_radius + min_margin

        # Coarse bounding-circle prune across all segment points at once
        d_center = np.linalg.norm(pts[:, None, :] - c_sub[None, :, :], axis=2)
        near_mask = d_center < r_sub[None, :]
        if not np.any(near_mask):
            return True

        # Exact ellipse check only on points whose bounding circle overlaps the safety margin
        pt_ids = np.where(np.any(near_mask, axis=1))[0]
        for pid in pt_ids:
            active_cand = cand[near_mask[pid]]
            dists, _ = self.batch_distance_and_grad(pts[pid], active_cand)
            if float(np.min(dists)) - robot_radius < min_margin:
                return False
        return True

    def batch_distance_and_grad(
        self,
        point: np.ndarray,
        indices: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Exact Euclidean distance and outward gradient from `point` to indexed ellipses."""
        c = self.centers[indices]        # (K, 2)
        e = self.axes[indices]           # (K, 2), e0 >= e1 > 0
        R = self.rot_mats[indices]       # (K, 2, 2)

        delta = point[None, :] - c       # (K, 2)
        # Transform point into each ellipse's principal local coordinates: local = R^T @ delta
        local = np.einsum("kji,kj->ki", R, delta)
        signs = np.where(local >= 0.0, 1.0, -1.0)
        y = np.abs(local)

        e0 = e[:, 0]
        e1 = e[:, 1]
        y0 = y[:, 0]
        y1 = y[:, 1]

        norm_sq = (y0 / e0) ** 2 + (y1 / e1) ** 2
        outside = norm_sq > 1.0

        dist = np.empty(len(indices), dtype=np.float64)
        grad_local = np.zeros((len(indices), 2), dtype=np.float64)

        if np.any(outside):
            e0_o, e1_o = e0[outside], e1[outside]
            y0_o, y1_o = y0[outside], y1[outside]

            # Solve monotone F(t) = (e0*y0/(t+e0^2))^2 + (e1*y1/(t+e1^2))^2 - 1 = 0 on [0, t_hi]
            t_lo = np.zeros_like(y0_o)
            t_hi = np.hypot(e0_o * y0_o, e1_o * y1_o)
            e0_sq = e0_o * e0_o
            e1_sq = e1_o * e1_o

            for _ in range(28):
                t_mid = 0.5 * (t_lo + t_hi)
                val = (e0_o * y0_o / (t_mid + e0_sq)) ** 2 + (
                    e1_o * y1_o / (t_mid + e1_sq)
                ) ** 2 - 1.0
                go_right = val > 0.0
                t_lo = np.where(go_right, t_mid, t_lo)
                t_hi = np.where(go_right, t_hi, t_mid)

            t_star = 0.5 * (t_lo + t_hi)
            x0 = e0_sq * y0_o / (t_star + e0_sq)
            x1 = e1_sq * y1_o / (t_star + e1_sq)
            dx = y0_o - x0
            dy = y1_o - x1
            d_out = np.hypot(dx, dy)
            safe_d = np.maximum(d_out, 1e-9)

            dist[outside] = d_out
            grad_local[outside, 0] = dx / safe_d
            grad_local[outside, 1] = dy / safe_d

        if np.any(~outside):
            inside = ~outside
            e0_i, e1_i = e0[inside], e1[inside]
            y0_i, y1_i = y0[inside], y1[inside]
            r_norm = np.sqrt(np.maximum(norm_sq[inside], 1e-12))
            # Smooth negative signed penetration depth inside the ellipse
            dist[inside] = (r_norm - 1.0) * np.minimum(e0_i, e1_i)
            g0 = y0_i / (e0_i * e0_i * r_norm)
            g1 = y1_i / (e1_i * e1_i * r_norm)
            gnorm = np.maximum(np.hypot(g0, g1), 1e-9)
            grad_local[inside, 0] = g0 / gnorm
            grad_local[inside, 1] = g1 / gnorm

        # Restore quadrant signs and rotate gradient back to world frame: grad_world = R @ (signs * grad_local)
        grad_local_signed = grad_local * signs
        grad_world = np.einsum("kij,kj->ki", R, grad_local_signed)
        return dist, grad_world


def normalize_quaternions(q: np.ndarray) -> np.ndarray:
    """Normalize (N, 4) quaternions safely."""
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    return q / np.maximum(norms, 1e-12)


def quats_to_rot_mats(q: np.ndarray) -> np.ndarray:
    """Convert (N, 4) unit quaternions (w, x, y, z) to (N, 3, 3) rotation matrices."""
    q = normalize_quaternions(q)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    R = np.empty((len(q), 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[:, 0, 1] = 2.0 * (x * y - z * w)
    R[:, 0, 2] = 2.0 * (x * z + y * w)

    R[:, 1, 0] = 2.0 * (x * y + z * w)
    R[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[:, 1, 2] = 2.0 * (y * z - x * w)

    R[:, 2, 0] = 2.0 * (x * z - y * w)
    R[:, 2, 1] = 2.0 * (y * z + x * w)
    R[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return R


def yaw_to_quat(yaw: float) -> np.ndarray:
    """Create a (w, x, y, z) quaternion for rotation about the Z axis."""
    half = 0.5 * yaw
    return np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float64)


def _add_textured_box(
    rng: np.random.Generator,
    center: Tuple[float, float, float],
    span: Tuple[float, float, float],
    yaw: float,
    color: Tuple[float, float, float],
    spacing: float,
    means_list: list,
    scales_list: list,
    rots_list: list,
    opacities_list: list,
    colors_list: list,
    include_top: bool = True,
    striped: bool = False,
) -> None:
    """Populate outer faces of a 3D box/wall with crisp surface-aligned 3D Gaussians."""
    lx, ly, lz = span
    c_y, s_y = np.cos(yaw), np.sin(yaw)
    rot_z = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]])

    nx = max(2, int(np.ceil(lx / spacing)))
    ny = max(2, int(np.ceil(ly / spacing)))
    nz = max(2, int(np.ceil(lz / spacing)))

    xs = np.linspace(-0.5 * lx + 0.5 * lx / nx, 0.5 * lx - 0.5 * lx / nx, nx) if nx > 1 else np.array([0.0])
    ys = np.linspace(-0.5 * ly + 0.5 * ly / ny, 0.5 * ly - 0.5 * ly / ny, ny) if ny > 1 else np.array([0.0])
    zs = np.linspace(-0.5 * lz + 0.5 * lz / nz, 0.5 * lz - 0.5 * lz / nz, nz) if nz > 1 else np.array([0.0])

    s_tang = 0.46 * spacing
    s_thick = 0.026
    base_col = np.asarray(color, dtype=np.float64)

    pts_local = []
    sc_local = []
    col_local = []

    def _shade(z_rel: float, face_gain: float, idx_u: int, idx_v: int) -> np.ndarray:
        # Subtle vertical baseboard/highlight gradient + optional stripe/brick pattern
        vert = 0.80 + 0.25 * (z_rel + 0.5)
        tex = 1.0
        if striped and ((idx_u + idx_v) % 2 == 0):
            tex = 0.78
        elif z_rel < -0.28:
            vert *= 0.72
        c = base_col * face_gain * vert * tex + rng.normal(0.0, 0.018, size=3)
        return np.clip(c, 0.0, 1.0)

    # +/- X faces (recessed slightly so 2-sigma envelope stays flush with box span)
    for sign_x, gain in ((1.0, 1.02), (-1.0, 0.84)):
        x_val = sign_x * max(0.01, 0.5 * lx - 1.5 * s_thick)
        for iy, y_val in enumerate(ys):
            for iz, z_val in enumerate(zs):
                pts_local.append([x_val, y_val, z_val])
                sc_local.append([s_thick, s_tang, s_tang])
                col_local.append(_shade(z_val / max(lz, 1e-3), gain, iy, iz))

    # +/- Y faces
    for sign_y, gain in ((1.0, 0.94), (-1.0, 0.76)):
        y_val = sign_y * max(0.01, 0.5 * ly - 1.5 * s_thick)
        for ix, x_val in enumerate(xs):
            for iz, z_val in enumerate(zs):
                pts_local.append([x_val, y_val, z_val])
                sc_local.append([s_tang, s_thick, s_tang])
                col_local.append(_shade(z_val / max(lz, 1e-3), gain, ix, iz))

    # Top face
    if include_top:
        z_val = 0.5 * lz - 0.02
        for ix, x_val in enumerate(xs):
            for iy, y_val in enumerate(ys):
                pts_local.append([x_val, y_val, z_val])
                sc_local.append([s_tang, s_tang, s_thick])
                c_top = np.clip(base_col * 1.14 + rng.normal(0.0, 0.015, size=3), 0.0, 1.0)
                col_local.append(c_top)

    pts_arr = np.asarray(pts_local, dtype=np.float64)
    world_pts = pts_arr @ rot_z.T + np.asarray(center, dtype=np.float64)
    count = len(world_pts)

    means_list.append(world_pts)
    scales_list.append(np.asarray(sc_local, dtype=np.float64))
    rots_list.append(np.tile(yaw_to_quat(yaw), (count, 1)))
    opacities_list.append(rng.uniform(0.92, 0.99, size=count))
    colors_list.append(np.asarray(col_local, dtype=np.float64))


def create_demo_3dgs_scene(seed: int = 42) -> GaussianScene:
    """Create a rich, surface-textured synthetic 3DGS indoor room scene (12m x 10m).

    Includes:
    - Crisp checkerboard floor tiles at z ~ -0.015m (filtered out by z_min = 0.05m).
    - Four architectural perimeter walls so camera views never look into empty void.
    - Seven shaded, surface-aligned indoor walls/crates/pillars.
    - An overhead safety gantry beam along the corridor at z = 1.48m (rover passes under).
    - Subtle low-opacity floaters to verify opacity pruning.
    """
    rng = np.random.default_rng(seed)
    means_l, scales_l, rots_l, opac_l, cols_l = [], [], [], [], []

    # 1. Crisp checkerboard floor tiles (z = -0.015m, ignored by obstacle height band)
    tile = 0.34
    fx = np.arange(0.17, 12.0, tile)
    fy = np.arange(0.17, 10.0, tile)
    gx, gy = np.meshgrid(fx, fy, indexing="ij")
    ix_g, iy_g = np.meshgrid(np.arange(len(fx)), np.arange(len(fy)), indexing="ij")
    checker = ((ix_g + iy_g) % 2 == 0).ravel()

    floor_pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, -0.015)])
    n_floor = len(floor_pts)
    floor_cols = np.where(
        checker[:, None],
        np.array([[0.89, 0.86, 0.79]]),
        np.array([[0.64, 0.68, 0.73]]),
    )
    floor_cols = np.clip(floor_cols + rng.normal(0.0, 0.015, size=(n_floor, 3)), 0.0, 1.0)

    means_l.append(floor_pts)
    scales_l.append(np.tile([0.16, 0.16, 0.012], (n_floor, 1)))
    rots_l.append(np.tile(yaw_to_quat(0.0), (n_floor, 1)))
    opac_l.append(np.full(n_floor, 0.96, dtype=np.float64))
    cols_l.append(floor_cols)

    # 2. Enclosing room perimeter walls (placed flush along room boundary 0..12 x 0..10)
    wall_col = (0.76, 0.78, 0.82)
    perimeter = [
        ((6.0, -0.04, 0.61), (12.2, 0.10, 1.22), 0.0),
        ((6.0, 10.04, 0.61), (12.2, 0.10, 1.22), 0.0),
        ((-0.04, 5.0, 0.61), (0.10, 10.2, 1.22), 0.0),
        ((12.04, 5.0, 0.61), (0.10, 10.2, 1.22), 0.0),
    ]
    for center, span, yaw in perimeter:
        _add_textured_box(
            rng, center, span, yaw, wall_col, 0.36,
            means_l, scales_l, rots_l, opac_l, cols_l, include_top=False,
        )

    # 3. Crisp surface-tiled indoor obstacles (same navigable layout, higher geometric fidelity)
    obstacles = [
        # (center_xyz, span_xyz, yaw_rad, rgb, spacing, striped)
        ((3.2, 3.2, 0.55), (0.36, 4.2, 1.10), 0.15, (0.76, 0.32, 0.25), 0.24, False),
        ((6.4, 6.6, 0.55), (0.36, 4.4, 1.10), -0.22, (0.24, 0.48, 0.72), 0.24, False),
        ((5.0, 2.1, 0.42), (1.30, 1.00, 0.84), 0.45, (0.82, 0.58, 0.20), 0.22, True),
        ((8.4, 3.0, 0.50), (1.50, 0.90, 1.00), -0.55, (0.28, 0.64, 0.44), 0.22, False),
        ((9.3, 7.2, 0.55), (1.10, 1.10, 1.10), 0.20, (0.58, 0.34, 0.68), 0.22, True),
        ((2.1, 7.6, 0.50), (1.40, 1.10, 1.00), 0.70, (0.74, 0.42, 0.24), 0.22, True),
        ((7.2, 4.5, 0.45), (0.75, 0.75, 0.90), 0.0, (0.86, 0.28, 0.28), 0.20, False),
    ]
    for center, span, yaw, col, spacing, striped in obstacles:
        _add_textured_box(
            rng, center, span, yaw, col, spacing,
            means_l, scales_l, rots_l, opac_l, cols_l, include_top=True, striped=striped,
        )

    # 4. Overhead clearance gantry beam across the corridor at z = 1.48m (rover passes safely beneath)
    _add_textured_box(
        rng,
        (4.7, 7.5, 1.48),
        (0.32, 3.2, 0.24),
        -0.85,
        (0.92, 0.72, 0.14),
        0.18,
        means_l,
        scales_l,
        rots_l,
        opac_l,
        cols_l,
        include_top=True,
        striped=True,
    )

    # 5. Subtle low-opacity reconstruction floaters (filtered out by min_opacity = 0.25)
    n_floaters = 14
    means_l.append(rng.uniform([1.5, 1.5, 0.20], [10.5, 8.5, 0.9], size=(n_floaters, 3)))
    scales_l.append(rng.uniform(0.03, 0.06, size=(n_floaters, 3)))
    rots_l.append(np.tile(yaw_to_quat(0.0), (n_floaters, 1)))
    opac_l.append(rng.uniform(0.03, 0.12, size=n_floaters))
    cols_l.append(rng.uniform(0.4, 0.7, size=(n_floaters, 3)))

    return GaussianScene(
        means=np.vstack(means_l),
        scales=np.vstack(scales_l),
        rotations=np.vstack(rots_l),
        opacities=np.concatenate(opac_l),
        colors=np.vstack(cols_l),
    )


def _add_hollow_shelf(
    rng: np.random.Generator,
    center_xy: Tuple[float, float],
    span: Tuple[float, float, float],
    yaw: float,
    box_colors: Tuple[Tuple[float, float, float], Tuple[float, float, float]],
    means_list: list,
    scales_list: list,
    rots_list: list,
    opacities_list: list,
    colors_list: list,
) -> None:
    """Build a multi-tier hollow warehouse shelf (4 steel posts + 2 decks + cargo crates)."""
    cx, cy = center_xy
    lx, ly, lz = span
    c_y, s_y = np.cos(yaw), np.sin(yaw)
    rot2 = np.array([[c_y, -s_y], [s_y, c_y]])

    def _world_xy(dx: float, dy: float) -> Tuple[float, float]:
        p = rot2 @ np.array([dx, dy])
        return float(cx + p[0]), float(cy + p[1])

    # 4 corner steel posts
    post_col = (0.24, 0.27, 0.32)
    hx, hy = 0.5 * lx - 0.06, 0.5 * ly - 0.06
    for sx in (-hx, hx):
        for sy in (-hy, hy):
            px, py = _world_xy(sx, sy)
            _add_textured_box(
                rng, (px, py, 0.5 * lz), (0.09, 0.09, lz), yaw, post_col, 0.16,
                means_list, scales_list, rots_list, opacities_list, colors_list,
                include_top=False,
            )

    # Lower and upper wooden deck boards (thin plates leave open bays between posts)
    wood_col = (0.68, 0.54, 0.36)
    for deck_z in (0.18, 0.68):
        _add_textured_box(
            rng, (cx, cy, deck_z), (lx, ly, 0.06), yaw, wood_col, 0.22,
            means_list, scales_list, rots_list, opacities_list, colors_list,
            include_top=True,
        )

    # Cargo crates placed asymmetrically on lower & upper decks for hollow depth cues
    b1x, b1y = _world_xy(-0.22 * lx, 0.0)
    _add_textured_box(
        rng, (b1x, b1y, 0.40), (0.38 * lx, 0.72 * ly, 0.34), yaw, box_colors[0], 0.16,
        means_list, scales_list, rots_list, opacities_list, colors_list,
        include_top=True, striped=True,
    )
    b2x, b2y = _world_xy(0.22 * lx, 0.0)
    _add_textured_box(
        rng, (b2x, b2y, 0.90), (0.38 * lx, 0.72 * ly, 0.34), yaw, box_colors[1], 0.16,
        means_list, scales_list, rots_list, opacities_list, colors_list,
        include_top=True, striped=False,
    )


def create_warehouse_3dgs_scene(seed: int = 42) -> GaussianScene:
    """Create a challenging 14m x 10m indoor warehouse 3DGS maze for stress-testing planning & control.

    Features:
    - No outer-wall shortcut: forces a ~22m multi-turn route through the interior.
    - Deceptive dead-end shelf alcove visible from start.
    - Two narrow doorway gantries (~1.20m wide) with overhead caution beams at z = 1.40m.
    - Tight hairpin U-turn around baffle wall #2 followed by a staggered S-bend slalom
      between multi-tier hollow shelving racks.
    - Checkerboard floor with amber threshold markings at both narrow doorways.
    """
    rng = np.random.default_rng(seed)
    means_l, scales_l, rots_l, opac_l, cols_l = [], [], [], [], []

    # 1. Checkerboard floor with doorway threshold highlights
    tile = 0.42
    fx = np.arange(0.21, 14.0, tile)
    fy = np.arange(0.21, 10.0, tile)
    gx, gy = np.meshgrid(fx, fy, indexing="ij")
    ix_g, iy_g = np.meshgrid(np.arange(len(fx)), np.arange(len(fy)), indexing="ij")
    x_flat = gx.ravel()
    y_flat = gy.ravel()
    checker = ((ix_g + iy_g) % 2 == 0).ravel()

    floor_pts = np.column_stack([x_flat, y_flat, np.full(gx.size, -0.015)])
    n_floor = len(floor_pts)
    floor_cols = np.where(
        checker[:, None],
        np.array([[0.88, 0.86, 0.80]]),
        np.array([[0.64, 0.69, 0.74]]),
    )
    # Paint yellow-amber floor markings inside the two narrow gantry thresholds
    gate1_zone = (np.abs(x_flat - 3.4) < 0.45) & (y_flat > 3.75) & (y_flat < 5.05)
    gate2_zone = (np.abs(x_flat - 10.2) < 0.45) & (y_flat > 6.35) & (y_flat < 7.68)
    floor_cols[gate1_zone | gate2_zone] = np.array([0.92, 0.76, 0.24])
    floor_cols = np.clip(floor_cols + rng.normal(0.0, 0.015, size=(n_floor, 3)), 0.0, 1.0)

    means_l.append(floor_pts)
    scales_l.append(np.tile([0.20, 0.20, 0.012], (n_floor, 1)))
    rots_l.append(np.tile(yaw_to_quat(0.0), (n_floor, 1)))
    opac_l.append(np.full(n_floor, 0.96, dtype=np.float64))
    cols_l.append(floor_cols)

    # 2. Perimeter room walls (flush along 0..14 x 0..10 boundary)
    perim_col = (0.74, 0.77, 0.81)
    perimeter = [
        ((7.0, -0.04, 0.61), (14.2, 0.10, 1.22), 0.0),
        ((7.0, 10.04, 0.61), (14.2, 0.10, 1.22), 0.0),
        ((-0.04, 5.0, 0.61), (0.10, 10.2, 1.22), 0.0),
        ((14.04, 5.0, 0.61), (0.10, 10.2, 1.22), 0.0),
    ]
    for center, span, yaw in perimeter:
        _add_textured_box(
            rng, center, span, yaw, perim_col, 0.42,
            means_l, scales_l, rots_l, opac_l, cols_l, include_top=False,
        )

    # 3. Structural baffle walls sealing outer shortcuts & creating two narrow doorways
    baffles = [
        # Wall #1 (x=3.4): lower y in [0, 3.8], upper y in [5.0, 10.0] -> Gate #1 y in [3.8, 5.0]
        ((3.4, 1.90, 0.60), (0.24, 3.80, 1.20), 0.0, (0.72, 0.34, 0.28)),
        ((3.4, 7.50, 0.60), (0.24, 5.00, 1.20), 0.0, (0.72, 0.34, 0.28)),
        # Wall #2 (x=6.8): y in [2.4, 10.0] -> forces hairpin U-turn at bottom y in [0, 2.4]
        ((6.8, 6.20, 0.60), (0.24, 7.60, 1.20), 0.0, (0.25, 0.48, 0.72)),
        # Wall #3 (x=10.2): lower y in [0, 6.4], upper y in [7.64, 10.0] -> Gate #2 y in [6.4, 7.64]
        ((10.2, 3.20, 0.60), (0.24, 6.40, 1.20), 0.0, (0.30, 0.58, 0.44)),
        ((10.2, 8.82, 0.60), (0.24, 2.36, 1.20), 0.0, (0.30, 0.58, 0.44)),
    ]
    for center, span, yaw, col in baffles:
        _add_textured_box(
            rng, center, span, yaw, col, 0.30,
            means_l, scales_l, rots_l, opac_l, cols_l, include_top=True, striped=False,
        )

    # 4. Two overhead caution gantry beams directly over Gate #1 and Gate #2 (z = 1.40m > z_max)
    for gx_c, gy_c in ((3.4, 4.40), (10.2, 7.02)):
        _add_textured_box(
            rng, (gx_c, gy_c, 1.40), (0.28, 1.75, 0.22), 0.0, (0.94, 0.74, 0.14), 0.18,
            means_l, scales_l, rots_l, opac_l, cols_l, include_top=True, striped=True,
        )

    # 5. Multi-tier hollow warehouse shelving racks (dead-end + Zone 2 + Zone 3 S-bend + Zone 4)
    shelves = [
        # Dead-end decoy alcove (top-left)
        ((1.55, 7.45), (1.40, 0.68, 1.15), 0.0, ((0.82, 0.52, 0.18), (0.28, 0.58, 0.74))),
        # Zone 2 upper landmark shelf
        ((5.10, 7.65), (1.60, 0.70, 1.15), 0.0, ((0.64, 0.36, 0.68), (0.86, 0.58, 0.18))),
        # Zone 3 staggered S-bend racks (force Right -> Left -> Right slalom going North)
        ((7.85, 3.70), (1.42, 0.66, 1.15), 0.0, ((0.84, 0.36, 0.26), (0.32, 0.64, 0.46))),
        ((9.15, 5.70), (1.42, 0.66, 1.15), 0.0, ((0.26, 0.50, 0.76), (0.86, 0.62, 0.20))),
        # Zone 4 dispatch bay rack
        ((12.35, 4.10), (1.50, 0.70, 1.15), -0.35, ((0.62, 0.34, 0.68), (0.80, 0.46, 0.24))),
    ]
    for c_xy, span, yaw, bcols in shelves:
        _add_hollow_shelf(rng, c_xy, span, yaw, bcols, means_l, scales_l, rots_l, opac_l, cols_l)

    # 6. Interior slalom crates adding turn resistance
    crates = [
        ((5.10, 3.45, 0.44), (0.80, 0.80, 0.88), 0.40, (0.86, 0.54, 0.18), 0.22, True),
        ((11.65, 5.85, 0.40), (0.72, 0.72, 0.80), 0.50, (0.76, 0.30, 0.36), 0.22, True),
    ]
    for center, span, yaw, col, spacing, striped in crates:
        _add_textured_box(
            rng, center, span, yaw, col, spacing,
            means_l, scales_l, rots_l, opac_l, cols_l, include_top=True, striped=striped,
        )

    # 7. Subtle low-opacity floaters (pruned by min_opacity = 0.25)
    n_floaters = 16
    means_l.append(rng.uniform([1.0, 1.0, 0.20], [13.0, 9.0, 0.9], size=(n_floaters, 3)))
    scales_l.append(rng.uniform(0.03, 0.06, size=(n_floaters, 3)))
    rots_l.append(np.tile(yaw_to_quat(0.0), (n_floaters, 1)))
    opac_l.append(rng.uniform(0.03, 0.12, size=n_floaters))
    cols_l.append(rng.uniform(0.4, 0.7, size=(n_floaters, 3)))

    return GaussianScene(
        means=np.vstack(means_l),
        scales=np.vstack(scales_l),
        rotations=np.vstack(rots_l),
        opacities=np.concatenate(opac_l),
        colors=np.vstack(cols_l),
    )


def load_3dgs_ply(ply_path: str | Path, max_gaussians: Optional[int] = None) -> GaussianScene:
    """Parse a standard 3DGS .ply file (binary_little_endian or ascii) without extra deps.

    Standard 3DGS properties:
    x, y, z, opacity (logit), scale_0..2 (log-scale), rot_0..3, f_dc_0..2 (SH DC color).
    """
    path = Path(ply_path)
    with path.open("rb") as f:
        header_lines = []
        while True:
            line = f.readline().decode("ascii", errors="strict").strip()
            header_lines.append(line)
            if line == "end_header":
                break

        fmt = "ascii"
        vertex_count = 0
        in_vertex = False
        props = []
        for line in header_lines:
            tokens = line.split()
            if not tokens:
                continue
            if tokens[0] == "format":
                fmt = tokens[1]
            elif tokens[0] == "element":
                in_vertex = tokens[1] == "vertex"
                if in_vertex:
                    vertex_count = int(tokens[2])
            elif tokens[0] == "property" and in_vertex:
                props.append((tokens[1], tokens[2]))

        ply_to_np = {
            "float": "f4",
            "float32": "f4",
            "double": "f8",
            "float64": "f8",
            "uchar": "u1",
            "uint8": "u1",
            "int": "i4",
            "int32": "i4",
        }

        if fmt == "binary_little_endian":
            dtype = np.dtype([(name, "<" + ply_to_np[ptype]) for ptype, name in props])
            data = np.fromfile(f, dtype=dtype, count=vertex_count)
        elif fmt == "ascii":
            rows = []
            for _ in range(vertex_count):
                rows.append([float(v) for v in f.readline().decode("ascii").split()])
            arr = np.asarray(rows, dtype=np.float64)
            names = [name for _, name in props]
            data = {name: arr[:, i] for i, name in enumerate(names)}
        else:
            raise ValueError(f"Unsupported PLY format: {fmt}")

    def _get(col: str, default: float = 0.0) -> np.ndarray:
        if isinstance(data, dict):
            return data.get(col, np.full(vertex_count, default, dtype=np.float64))
        if col in data.dtype.names:
            return data[col].astype(np.float64)
        return np.full(vertex_count, default, dtype=np.float64)

    means = np.column_stack([_get("x"), _get("y"), _get("z")])
    # 3DGS stores scales in log space and opacity in logit space
    raw_scales = np.column_stack([_get("scale_0", -3.0), _get("scale_1", -3.0), _get("scale_2", -3.0)])
    scales = np.exp(np.clip(raw_scales, -10.0, 4.0))

    raw_opac = _get("opacity", 2.0)
    opacities = 1.0 / (1.0 + np.exp(-np.clip(raw_opac, -20.0, 20.0)))

    rots = np.column_stack([
        _get("rot_0", 1.0),
        _get("rot_1", 0.0),
        _get("rot_2", 0.0),
        _get("rot_3", 0.0),
    ])
    rots = normalize_quaternions(rots)

    # Convert 0-th order SH DC component to approximate RGB in [0, 1]
    sh_c0 = 0.28209479177387814
    colors = np.column_stack([_get("f_dc_0"), _get("f_dc_1"), _get("f_dc_2")]) * sh_c0 + 0.5
    colors = np.clip(colors, 0.0, 1.0)

    if max_gaussians is not None and len(means) > max_gaussians:
        # Keep highest-opacity Gaussians when downsampling large scenes
        top_idx = np.argpartition(opacities, -max_gaussians)[-max_gaussians:]
        means = means[top_idx]
        scales = scales[top_idx]
        rots = rots[top_idx]
        opacities = opacities[top_idx]
        colors = colors[top_idx]

    return GaussianScene(means=means, scales=scales, rotations=rots, opacities=opacities, colors=colors)


def project_to_2d_obstacles(
    scene: GaussianScene,
    z_min: float = 0.05,
    z_max: float = 1.25,
    min_opacity: float = 0.25,
    max_scale: float = 1.5,
    n_sigma: float = 2.0,
    dedup_cell: float = 0.04,
) -> ObstacleEllipses2D:
    """Filter valid obstacle Gaussians in rover height band and project 3D covariances to 2D.

    Args:
        scene: Input 3DGS scene.
        z_min: Minimum height (filters out flat ground floor splats).
        z_max: Maximum height (filters out ceiling/high overhead arches).
        min_opacity: Threshold to prune low-opacity floating noise ("floaters").
        max_scale: Prune abnormally stretched background Gaussians.
        n_sigma: Confidence boundary multiplier for collision ellipsoid size.
    """
    mask = (
        (scene.opacities >= min_opacity)
        & (scene.means[:, 2] >= z_min)
        & (scene.means[:, 2] <= z_max)
        & (np.max(scene.scales, axis=1) <= max_scale)
    )
    if not np.any(mask):
        return ObstacleEllipses2D(
            centers=np.empty((0, 2)),
            axes=np.empty((0, 2)),
            rot_mats=np.empty((0, 2, 2)),
            opacities=np.empty((0,)),
            colors=np.empty((0, 3)),
            bound_radii=np.empty((0,)),
            kdtree=None,
        )

    means = scene.means[mask]
    scales = scene.scales[mask]
    rots = scene.rotations[mask]
    opacs = scene.opacities[mask]
    cols = scene.colors[mask]

    # 3D Covariance: Sigma = R * diag(s^2) * R^T, projected to XY submatrix Sigma[:2, :2]
    R3 = quats_to_rot_mats(rots)
    S_sq = scales * scales
    R_scaled = R3 * S_sq[:, None, :]
    Sigma3 = np.einsum("nij,nkj->nik", R_scaled, R3)
    Sigma2 = Sigma3[:, :2, :2]

    # Eigendecompose symmetric 2x2 covariances -> ordered semi-axes (e0 >= e1)
    eigvals, eigvecs = np.linalg.eigh(Sigma2)
    eigvals = np.maximum(eigvals, 1e-6)
    # eigh returns ascending eigenvalues; flip so index 0 is major semi-axis
    eigvals = eigvals[:, ::-1]
    eigvecs = eigvecs[:, :, ::-1]

    axes = n_sigma * np.sqrt(eigvals)
    centers = means[:, :2]
    bound_radii = axes[:, 0].copy()

    # Collapse vertically stacked duplicate Gaussians at the same (x, y) column (keep widest)
    if dedup_cell > 0.0 and len(centers) > 1:
        order = np.argsort(-bound_radii)
        q_xy = np.round(centers[order] / dedup_cell).astype(np.int64)
        _, uniq_pos = np.unique(q_xy, axis=0, return_index=True)
        keep_idx = order[np.sort(uniq_pos)]
        centers = centers[keep_idx]
        axes = axes[keep_idx]
        eigvecs = eigvecs[keep_idx]
        opacs = opacs[keep_idx]
        cols = cols[keep_idx]
        bound_radii = bound_radii[keep_idx]

    return ObstacleEllipses2D(
        centers=centers,
        axes=axes,
        rot_mats=eigvecs,
        opacities=opacs,
        colors=cols,
        bound_radii=bound_radii,
        kdtree=cKDTree(centers),
    )


def rasterize_occupancy_grid(
    obstacles: ObstacleEllipses2D,
    bounds: Tuple[float, float, float, float],
    resolution: float,
    robot_radius: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize 2D Gaussian obstacle ellipses into an inflated binary occupancy grid.

    Returns:
        occ_grid: (ny, nx) boolean array, True where occupied/inflated.
        xs: (nx,) cell center x coordinates.
        ys: (ny,) cell center y coordinates.
    """
    x_min, x_max, y_min, y_max = bounds
    nx = int(np.ceil((x_max - x_min) / resolution))
    ny = int(np.ceil((y_max - y_min) / resolution))
    xs = x_min + (np.arange(nx) + 0.5) * resolution
    ys = y_min + (np.arange(ny) + 0.5) * resolution

    raw_occ = np.zeros((ny, nx), dtype=bool)
    if len(obstacles.centers) == 0:
        return raw_occ, xs, ys

    # Rasterize each ellipse locally inside its bounding box for speed
    for idx in range(len(obstacles.centers)):
        cx, cy = obstacles.centers[idx]
        e0, e1 = obstacles.axes[idx]
        R = obstacles.rot_mats[idx]
        br = e0 + resolution

        ix0 = max(0, int(np.floor((cx - br - x_min) / resolution)))
        ix1 = min(nx, int(np.ceil((cx + br - x_min) / resolution)))
        iy0 = max(0, int(np.floor((cy - br - y_min) / resolution)))
        iy1 = min(ny, int(np.ceil((cy + br - y_min) / resolution)))
        if ix0 >= ix1 or iy0 >= iy1:
            continue

        gx, gy = np.meshgrid(xs[ix0:ix1], ys[iy0:iy1])
        dx = gx - cx
        dy = gy - cy
        u = R[0, 0] * dx + R[1, 0] * dy
        v = R[0, 1] * dx + R[1, 1] * dy
        inside = (u / e0) ** 2 + (v / e1) ** 2 <= 1.0
        raw_occ[iy0:iy1, ix0:ix1] |= inside

    # Exact circular Minkowski dilation on the discrete grid using robot_radius (+ small safety margin)
    r_cells = int(np.ceil((robot_radius + 0.5 * resolution) / resolution))
    if r_cells > 0:
        yy, xx = np.ogrid[-r_cells : r_cells + 1, -r_cells : r_cells + 1]
        disk = (xx * xx + yy * yy) <= (r_cells * r_cells)
        occ_grid = binary_dilation(raw_occ, structure=disk)
    else:
        occ_grid = raw_occ

    # Treat outer map border (1 cell) as occupied boundary
    occ_grid[0, :] = True
    occ_grid[-1, :] = True
    occ_grid[:, 0] = True
    occ_grid[:, -1] = True
    return occ_grid, xs, ys
