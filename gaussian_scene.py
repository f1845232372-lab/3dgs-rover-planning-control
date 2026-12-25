"""3DGS scene representation, standard .ply parser, and 2D ground collision projection.

This module bridges 3D Gaussian Splatting (3DGS) primitives (position, scale,
quaternion rotation, opacity, color) to 2D ground rover planning & control:
1. Generates a synthetic indoor/courtyard 3DGS scene OR loads a real .ply file.
2. Filters out low-opacity floaters and out-of-height Gaussians (floor/ceiling).
3. Projects each 3D Gaussian covariance onto the XY ground plane as a 2D ellipse.
4. Provides exact 2D point-to-ellipse Euclidean clearance and occupancy grid rasterization.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label as cc_label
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


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of (w, x, y, z) quaternions with broadcasting support."""
    q1 = np.asarray(q1, dtype=np.float64)
    q2 = np.asarray(q2, dtype=np.float64)
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    out = np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    return out / np.maximum(norms, 1e-12)


def rot_mat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert a single (3, 3) proper rotation matrix to unit quaternion (w, x, y, z)."""
    R = np.asarray(R, dtype=np.float64)
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * np.sqrt(max(tr + 1.0, 1e-12))
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(max(1.0 + R[0, 0] - R[1, 1] - R[2, 2], 1e-12))
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(max(1.0 + R[1, 1] - R[0, 0] - R[2, 2], 1e-12))
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(max(1.0 + R[2, 2] - R[0, 0] - R[1, 1], 1e-12))
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / max(float(np.linalg.norm(q)), 1e-12)


def _rotation_between_vectors(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Compute minimal-angle (3, 3) rotation matrix aligning unit vector v_from -> v_to."""
    a = np.asarray(v_from, dtype=np.float64)
    b = np.asarray(v_to, dtype=np.float64)
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    b = b / max(float(np.linalg.norm(b)), 1e-12)
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 1.0 - 1e-9:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-9:
        # 180-degree flip about any axis orthogonal to a
        ortho = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(a[0]) > 0.9:
            ortho = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = np.cross(a, ortho)
        axis /= max(float(np.linalg.norm(axis)), 1e-12)
        K = np.array(
            [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
            dtype=np.float64,
        )
        return np.eye(3, dtype=np.float64) + 2.0 * (K @ K)

    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    K = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + K + (K @ K) * ((1.0 - c) / max(s * s, 1e-12))


@dataclass
class GroundAlignmentInfo:
    """Diagnostics returned by automatic RANSAC ground-plane leveling."""

    rotation: np.ndarray       # (3, 3) world alignment rotation matrix
    translation: np.ndarray    # (3,) translation applied after rotation & scaling
    scale_factor: float        # Metric scale applied before alignment
    plane_normal: np.ndarray   # (3,) detected floor normal in input coordinates
    tilt_deg: float            # Corrected tilt angle relative to +Z (degrees)
    inlier_count: int          # Floor inlier Gaussian count
    inlier_ratio: float        # Fraction of candidate floor points on the fitted plane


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


def voxel_downsample_scene(
    scene: GaussianScene,
    voxel_size: float = 0.05,
    min_opacity: float = 0.05,
    max_scale: Optional[float] = None,
    max_per_voxel: int = 1,
    max_gaussians: Optional[int] = None,
) -> GaussianScene:
    """Spatially uniform 3D voxel downsampling for large real-world 3DGS scenes (500k~1.5M+).

    Unlike naive top-k opacity truncation (which concentrates points in one textured corner),
    3D voxel reduction preserves uniform wall/floor/obstacle coverage across the whole scene
    in O(N log N) vectorized NumPy operations.
    """
    n_in = len(scene.means)
    if n_in == 0:
        return scene

    keep_mask = scene.opacities >= min_opacity
    if max_scale is not None:
        keep_mask &= np.max(scene.scales, axis=1) <= max_scale
    if not np.any(keep_mask):
        return GaussianScene(
            means=np.empty((0, 3), dtype=np.float64),
            scales=np.empty((0, 3), dtype=np.float64),
            rotations=np.empty((0, 4), dtype=np.float64),
            opacities=np.empty((0,), dtype=np.float64),
            colors=np.empty((0, 3), dtype=np.float64),
        )

    means = scene.means[keep_mask]
    scales = scene.scales[keep_mask]
    rots = scene.rotations[keep_mask]
    opacs = scene.opacities[keep_mask]
    cols = scene.colors[keep_mask]

    if voxel_size > 0.0 and len(means) > 1:
        origin = np.min(means, axis=0)
        q = np.floor((means - origin) / voxel_size).astype(np.int64)
        # Pack (qx, qy, qz) into a 64-bit integer key if spans fit in 20 bits (~52 km at 5 cm)
        q_max = np.max(q, axis=0)
        if np.all(q_max < (1 << 20)):
            keys = (q[:, 0] << 40) | (q[:, 1] << 20) | q[:, 2]
            order = np.lexsort((-opacs, keys))
            keys_sorted = keys[order]
            is_new = np.empty(len(keys_sorted), dtype=bool)
            is_new[0] = True
            is_new[1:] = keys_sorted[1:] != keys_sorted[:-1]
        else:
            # Fallback for extreme outlier spans: lexsort directly on 3 coordinates + opacity
            order = np.lexsort((-opacs, q[:, 2], q[:, 1], q[:, 0]))
            q_sorted = q[order]
            is_new = np.empty(len(q_sorted), dtype=bool)
            is_new[0] = True
            is_new[1:] = np.any(q_sorted[1:] != q_sorted[:-1], axis=1)

        if max_per_voxel <= 1:
            sel = order[is_new]
        else:
            # Vectorized rank-within-voxel check
            idx_range = np.arange(len(order), dtype=np.int64)
            group_start = np.maximum.accumulate(np.where(is_new, idx_range, 0))
            rank = idx_range - group_start
            sel = order[rank < max_per_voxel]

        means = means[sel]
        scales = scales[sel]
        rots = rots[sel]
        opacs = opacs[sel]
        cols = cols[sel]

    if max_gaussians is not None and len(means) > max_gaussians:
        top_idx = np.argpartition(opacs, -max_gaussians)[-max_gaussians:]
        means = means[top_idx]
        scales = scales[top_idx]
        rots = rots[top_idx]
        opacs = opacs[top_idx]
        cols = cols[top_idx]

    return GaussianScene(
        means=means,
        scales=scales,
        rotations=rots,
        opacities=opacs,
        colors=cols,
    )


def align_scene_to_ground(
    scene: GaussianScene,
    min_opacity: float = 0.25,
    ransac_iters: int = 320,
    inlier_thresh: float = 0.045,
    scale_factor: float = 1.0,
    up_hint: Optional[Tuple[float, float, float]] = None,
    shift_xy_to_positive: bool = False,
    seed: int = 42,
) -> Tuple[GaussianScene, GroundAlignmentInfo]:
    """Automatically level a tilted/arbitrary-orientation 3DGS scene onto the Z=0 ground plane.

    Handles real COLMAP / 3DGS .ply exports that are tilted, Y-down, or offset from Z=0:
    1. Applies optional metric `scale_factor`.
    2. Detects the dominant flat floor plane via batched RANSAC + one-sidedness & room-span scoring.
    3. Refines the floor normal via SVD on inliers, rotates BOTH Gaussian `means` and `rotations`
       (exact Hamilton quaternion composition), and shifts the fitted floor to Z = 0.0 m.
    """
    means = scene.means.astype(np.float64) * float(scale_factor)
    scales = scene.scales.astype(np.float64) * float(scale_factor)
    rots = normalize_quaternions(scene.rotations.astype(np.float64))
    opacs = scene.opacities.astype(np.float64)
    cols = scene.colors.astype(np.float64)

    if len(means) < 10:
        info = GroundAlignmentInfo(
            rotation=np.eye(3),
            translation=np.zeros(3),
            scale_factor=float(scale_factor),
            plane_normal=np.array([0.0, 0.0, 1.0]),
            tilt_deg=0.0,
            inlier_count=len(means),
            inlier_ratio=1.0,
        )
        return GaussianScene(means, scales, rots, opacs, cols), info

    # Filter out low-opacity floaters and extreme spatial outliers
    max_s = np.max(scales, axis=1)
    min_s = np.min(scales, axis=1)
    valid = (opacs >= min_opacity) & (max_s <= 2.5 * max(1.0, abs(scale_factor)))
    if int(np.sum(valid)) < 30:
        valid = opacs >= np.percentile(opacs, 30)

    pts_valid = means[valid]
    lo_b = np.percentile(pts_valid, 1.0, axis=0)
    hi_b = np.percentile(pts_valid, 99.0, axis=0)
    in_core = np.all((pts_valid >= lo_b) & (pts_valid <= hi_b), axis=1)
    pts_core = pts_valid[in_core] if int(np.sum(in_core)) >= 30 else pts_valid

    # Adapt RANSAC plane thickness gently only for wildly uncalibrated COLMAP scales
    core_spans = np.percentile(pts_core, 95.0, axis=0) - np.percentile(pts_core, 5.0, axis=0)
    min_span = float(np.min(core_spans))
    eff_thresh = float(inlier_thresh)
    if min_span < 1.2:
        eff_thresh = max(0.008, min(eff_thresh, 0.025 * min_span))
    elif min_span > 15.0:
        eff_thresh = max(eff_thresh, 0.015 * min_span)

    # Prefer flat disc-like splats (typical of floor/wall surfaces in 3DGS) as RANSAC seeds
    flat_mask = (min_s[valid] / np.maximum(max_s[valid], 1e-6)) < 0.45
    if int(np.sum(in_core)) >= 30:
        flat_core = pts_valid[in_core & flat_mask]
    else:
        flat_core = pts_valid[flat_mask]

    cand_pts = flat_core if len(flat_core) >= 120 else pts_core
    rng = np.random.default_rng(seed)
    max_eval = 18000
    if len(cand_pts) > max_eval:
        idx_sub = rng.choice(len(cand_pts), size=max_eval, replace=False)
        eval_pts = cand_pts[idx_sub]
    else:
        eval_pts = cand_pts

    if len(pts_core) > max_eval:
        core_eval = pts_core[rng.choice(len(pts_core), size=max_eval, replace=False)]
    else:
        core_eval = pts_core

    up_vec = None
    if up_hint is not None:
        up_vec = np.asarray(up_hint, dtype=np.float64)
        up_vec = up_vec / max(float(np.linalg.norm(up_vec)), 1e-12)

    # Generate candidate plane normals & offsets from batched random 3-point triplets + PCA/axes
    n_eval = len(eval_pts)
    tri_idx = rng.integers(0, n_eval, size=(ransac_iters, 3))
    p0 = eval_pts[tri_idx[:, 0]]
    p1 = eval_pts[tri_idx[:, 1]]
    p2 = eval_pts[tri_idx[:, 2]]
    normals_tri = np.cross(p1 - p0, p2 - p0)
    norms = np.linalg.norm(normals_tri, axis=1)
    good_tri = norms > 1e-4
    normals_list = []
    offsets_list = []
    if np.any(good_tri):
        n_good = normals_tri[good_tri] / norms[good_tri, None]
        d_good = np.einsum("ij,ij->i", n_good, p0[good_tri])
        normals_list.append(n_good)
        offsets_list.append(d_good)

    # Add PCA principal axes (room height is usually the smallest-variance axis) + canonical axes
    centered = core_eval - np.mean(core_eval, axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    extra_normals = np.vstack([vt, np.eye(3, dtype=np.float64)])
    if up_vec is not None:
        extra_normals = np.vstack([extra_normals, up_vec[None, :]])
    for n_ax in extra_normals:
        proj_ax = eval_pts @ n_ax
        for q_pct in (2.0, 5.0, 10.0, 90.0, 95.0, 98.0):
            normals_list.append(n_ax[None, :])
            offsets_list.append(np.array([float(np.percentile(proj_ax, q_pct))]))

    cand_normals = np.vstack(normals_list)
    cand_offsets = np.concatenate(offsets_list)

    best_score = -1.0
    best_n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    best_d = 0.0
    best_inliers = 0

    for n_vec, d_val in zip(cand_normals, cand_offsets):
        if up_vec is not None:
            dot_up = float(np.dot(n_vec, up_vec))
            if abs(dot_up) < 0.65:
                continue
            if dot_up < 0.0:
                n_vec = -n_vec
                d_val = -d_val

        proj_e = eval_pts @ n_vec
        inlier_mask = np.abs(proj_e - d_val) <= eff_thresh
        n_in = int(np.sum(inlier_mask))
        if n_in < 20:
            continue

        # Check one-sidedness on the whole scene core: a real floor lies at the bottom boundary
        proj_c = core_eval @ n_vec
        frac_above = float(np.mean(proj_c >= d_val - eff_thresh))
        frac_below = float(np.mean(proj_c <= d_val + eff_thresh))

        if up_vec is not None:
            # With an explicit up hint, floor must have the scene predominantly above it
            one_sided = frac_above
            if one_sided < 0.65:
                continue
        else:
            # Flip normal so scene lies predominantly on the +n side
            if frac_below > frac_above:
                n_vec = -n_vec
                d_val = -d_val
                one_sided = frac_below
                proj_c = -proj_c
            else:
                one_sided = frac_above
            if one_sided < 0.72:
                continue

        # Rooms are typically shorter vertically than horizontally -> compact span along floor normal
        span_n = max(float(np.percentile(proj_c, 96) - np.percentile(proj_c, 4)), 0.25)
        # Measure 2D footprint spread of inliers on the plane (floor covers a broad 2D area)
        in_pts = eval_pts[inlier_mask]
        cov_in = np.cov(in_pts.T) if len(in_pts) > 3 else np.eye(3)
        eig_in = np.sort(np.maximum(np.linalg.eigvalsh(cov_in), 0.0))
        area_proxy = float(np.sqrt(eig_in[1] * eig_in[2]) + 0.1)

        # Combine inlier support, 2D planar area, one-sidedness, and vertical compactness
        score = float(n_in) * (one_sided ** 2) * (area_proxy ** 0.35) / (span_n ** 0.55)
        if score > best_score:
            best_score = score
            best_n = n_vec.copy()
            best_d = float(d_val)
            best_inliers = n_in

    # Refine winning floor plane using SVD least-squares on all core inliers
    proj_all = eval_pts @ best_n
    inlier_mask = np.abs(proj_all - best_d) <= eff_thresh
    if int(np.sum(inlier_mask)) >= 10:
        in_pts = eval_pts[inlier_mask]
        centroid = np.mean(in_pts, axis=0)
        _, _, vt_in = np.linalg.svd(in_pts - centroid, full_matrices=False)
        refined_n = vt_in[-1]
        if float(np.dot(refined_n, best_n)) < 0.0:
            refined_n = -refined_n
        best_n = refined_n / max(float(np.linalg.norm(refined_n)), 1e-12)
        best_d = float(np.dot(best_n, centroid))
        best_inliers = int(np.sum(np.abs(eval_pts @ best_n - best_d) <= eff_thresh))

    # Ensure normal points toward the interior bulk of the scene (+Z up)
    if up_vec is not None:
        if float(np.dot(best_n, up_vec)) < 0.0:
            best_n = -best_n
            best_d = -best_d
    elif float(np.median(core_eval @ best_n)) < best_d:
        best_n = -best_n
        best_d = -best_d

    target_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    R_align = _rotation_between_vectors(best_n, target_up)
    q_align = rot_mat_to_quat(R_align)

    means_rot = means @ R_align.T
    rots_aligned = quat_multiply(q_align, rots)

    # Shift Z so the fitted floor sits cleanly at z = 0.0 m
    in_z = (eval_pts[inlier_mask] @ R_align.T)[:, 2] if np.any(inlier_mask) else (means_rot[:, 2])
    floor_z = float(np.median(in_z))
    trans = np.array([0.0, 0.0, -floor_z], dtype=np.float64)
    if shift_xy_to_positive:
        core_rot = core_eval @ R_align.T
        min_xy = np.percentile(core_rot[:, :2], 2.0, axis=0)
        trans[0] = 0.5 - float(min_xy[0])
        trans[1] = 0.5 - float(min_xy[1])

    means_aligned = means_rot + trans[None, :]
    tilt_deg = float(np.degrees(np.arccos(np.clip(float(np.dot(best_n, target_up)), -1.0, 1.0))))
    info = GroundAlignmentInfo(
        rotation=R_align,
        translation=trans,
        scale_factor=float(scale_factor),
        plane_normal=best_n,
        tilt_deg=tilt_deg,
        inlier_count=best_inliers,
        inlier_ratio=float(best_inliers / max(len(eval_pts), 1)),
    )
    return GaussianScene(means_aligned, scales, rots_aligned, opacs, cols), info


def calibrate_room_scale(
    scene: GaussianScene,
    target_ceiling_m: float = 2.6,
    min_opacity: float = 0.25,
    only_if_uncalibrated: bool = True,
) -> Tuple[GaussianScene, float]:
    """Auto-calibrate uncalibrated COLMAP/3DGS scene units to realistic indoor meters.

    Inspects the vertical span of core interior splats above the aligned Z=0 floor.
    If the 95th-percentile ceiling height falls outside realistic room heights [1.8, 3.8] m
    (or `only_if_uncalibrated=False`), uniformly scales `means` and `scales` to match
    `target_ceiling_m`.
    """
    mask = (scene.opacities >= min_opacity) & (scene.means[:, 2] >= -0.10)
    pts = scene.means[mask] if int(np.sum(mask)) >= 50 else scene.means
    if len(pts) < 20:
        return scene, 1.0

    lo_xy = np.percentile(pts[:, :2], 10.0, axis=0)
    hi_xy = np.percentile(pts[:, :2], 90.0, axis=0)
    in_xy = (
        (pts[:, 0] >= lo_xy[0])
        & (pts[:, 0] <= hi_xy[0])
        & (pts[:, 1] >= lo_xy[1])
        & (pts[:, 1] <= hi_xy[1])
    )
    z_core = pts[in_xy, 2] if int(np.sum(in_xy)) >= 30 else pts[:, 2]
    z_ceil = float(np.percentile(z_core, 95.0))
    if z_ceil <= 0.15:
        return scene, 1.0
    if only_if_uncalibrated and 1.8 <= z_ceil <= 3.8:
        return scene, 1.0

    factor = float(np.clip(target_ceiling_m / z_ceil, 0.15, 6.0))
    scaled = GaussianScene(
        means=scene.means * factor,
        scales=scene.scales * factor,
        rotations=scene.rotations,
        opacities=scene.opacities,
        colors=scene.colors,
    )
    return scaled, factor


def find_navigable_start_goal(
    scene: GaussianScene,
    obstacles: ObstacleEllipses2D,
    bounds: Tuple[float, float, float, float],
    robot_radius: float,
    resolution: float = 0.10,
    floor_z_band: Tuple[float, float] = (-0.22, 0.16),
    min_clearance_m: float = 0.30,
    require_floor_support: bool = True,
) -> Tuple[Tuple[float, float], Tuple[float, float], np.ndarray, np.ndarray, np.ndarray]:
    """Automatically discover a collision-free indoor `(start, goal)` pair in a real `.ply` scene.

    Uses reconstructed floor Gaussian support (`z in floor_z_band`) to distinguish real
    walkable indoor floor from exterior empty void outside the walls, extracts the largest
    connected walkable floor component, and runs a 2-pass geodesic BFS diameter search
    over high-clearance interior cells.

    Returns:
        (start_xy, goal_xy, occ_nav, xs, ys) where `occ_nav` marks all cells outside the
        connected walkable floor component as occupied so A* stays strictly indoors.
    """
    occ_grid, xs, ys = rasterize_occupancy_grid(
        obstacles, bounds=bounds, resolution=resolution, robot_radius=robot_radius
    )
    ny, nx = occ_grid.shape
    x_min, _, y_min, _ = bounds

    walkable = ~occ_grid
    if require_floor_support and len(scene.means) > 0:
        f_mask = (
            (scene.opacities >= 0.20)
            & (scene.means[:, 2] >= floor_z_band[0])
            & (scene.means[:, 2] <= floor_z_band[1])
        )
        f_pts = scene.means[f_mask, :2]
        if len(f_pts) >= 30:
            raw_floor = np.zeros((ny, nx), dtype=bool)
            fx = np.floor((f_pts[:, 0] - x_min) / resolution).astype(np.int64)
            fy = np.floor((f_pts[:, 1] - y_min) / resolution).astype(np.int64)
            in_b = (fx >= 0) & (fx < nx) & (fy >= 0) & (fy < ny)
            raw_floor[fy[in_b], fx[in_b]] = True
            # Bridge small camera-coverage gaps in floor reconstruction (~0.30 m radius)
            yy, xx = np.ogrid[-3:4, -3:4]
            disk = (xx * xx + yy * yy) <= 9
            floor_support = binary_dilation(raw_floor, structure=disk)
            cand_walk = (~occ_grid) & floor_support
            if int(np.sum(cand_walk)) >= 40:
                walkable = cand_walk

    if not np.any(walkable):
        # Last-resort fallback: relax to uninflated free center
        cx = 0.5 * (bounds[0] + bounds[1])
        cy = 0.5 * (bounds[2] + bounds[3])
        return (cx - 0.5, cy), (cx + 0.5, cy), occ_grid, xs, ys

    labels, num_comp = cc_label(walkable)
    if num_comp > 1:
        counts = np.bincount(labels.ravel())
        counts[0] = 0
        best_lbl = int(np.argmax(counts))
        comp_mask = labels == best_lbl
    else:
        comp_mask = walkable

    edt_m = distance_transform_edt(comp_mask) * resolution
    max_edt = float(np.max(edt_m))
    clr_thresh = min(min_clearance_m, max(0.05, 0.45 * max_edt))
    good_cells = comp_mask & (edt_m >= clr_thresh)
    if int(np.sum(good_cells)) < 2:
        good_cells = comp_mask

    def _bfs_furthest(seed_rc: Tuple[int, int]) -> Tuple[int, int]:
        dist_map = np.full((ny, nx), -1, dtype=np.int32)
        q: deque = deque([seed_rc])
        dist_map[seed_rc] = 0
        far_rc = seed_rc
        far_d = 0
        while q:
            r, c = q.popleft()
            d_cur = int(dist_map[r, c])
            if good_cells[r, c] and d_cur > far_d:
                far_d = d_cur
                far_rc = (r, c)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < ny and 0 <= nc < nx and comp_mask[nr, nc] and dist_map[nr, nc] == -1:
                    dist_map[nr, nc] = d_cur + 1
                    q.append((nr, nc))
        return far_rc

    seed_idx = int(np.argmax(np.where(comp_mask, edt_m, -1.0)))
    seed_rc = (seed_idx // nx, seed_idx % nx)
    rc_start = _bfs_furthest(seed_rc)
    rc_goal = _bfs_furthest(rc_start)

    start_xy = (float(xs[rc_start[1]]), float(ys[rc_start[0]]))
    goal_xy = (float(xs[rc_goal[1]]), float(ys[rc_goal[0]]))
    occ_nav = ~comp_mask
    return start_xy, goal_xy, occ_nav, xs, ys


def estimate_navigable_bounds(
    scene: GaussianScene,
    z_min: float = 0.05,
    z_max: float = 1.25,
    min_opacity: float = 0.25,
    margin: float = 0.4,
    percentile_clip: float = 1.0,
) -> Tuple[float, float, float, float]:
    """Compute robust XY map bounds ignoring distant COLMAP sky/background floaters."""
    mask = (
        (scene.opacities >= min_opacity)
        & (scene.means[:, 2] >= z_min)
        & (scene.means[:, 2] <= z_max)
    )
    pts = scene.means[mask, :2] if int(np.sum(mask)) >= 20 else scene.means[:, :2]
    if len(pts) == 0:
        return (0.0, 10.0, 0.0, 10.0)
    lo = np.percentile(pts, percentile_clip, axis=0) - margin
    hi = np.percentile(pts, 100.0 - percentile_clip, axis=0) + margin
    return (float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1]))


def save_3dgs_ply(scene: GaussianScene, ply_path: str | Path) -> Path:
    """Export a GaussianScene to a standard binary_little_endian 3DGS .ply file."""
    path = Path(ply_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(scene.means)

    sh_c0 = 0.28209479177387814
    f_dc = (np.clip(scene.colors, 0.0, 1.0) - 0.5) / sh_c0
    opac_clamped = np.clip(scene.opacities, 1e-5, 1.0 - 1e-5)
    opac_logit = np.log(opac_clamped / (1.0 - opac_clamped))
    log_scales = np.log(np.maximum(scene.scales, 1e-6))
    rots = normalize_quaternions(scene.rotations)

    prop_names = [
        "x", "y", "z",
        "f_dc_0", "f_dc_1", "f_dc_2",
        "opacity",
        "scale_0", "scale_1", "scale_2",
        "rot_0", "rot_1", "rot_2", "rot_3",
    ]
    dtype = np.dtype([(name, "<f4") for name in prop_names])
    arr = np.empty(n, dtype=dtype)
    arr["x"] = scene.means[:, 0].astype(np.float32)
    arr["y"] = scene.means[:, 1].astype(np.float32)
    arr["z"] = scene.means[:, 2].astype(np.float32)
    arr["f_dc_0"] = f_dc[:, 0].astype(np.float32)
    arr["f_dc_1"] = f_dc[:, 1].astype(np.float32)
    arr["f_dc_2"] = f_dc[:, 2].astype(np.float32)
    arr["opacity"] = opac_logit.astype(np.float32)
    arr["scale_0"] = log_scales[:, 0].astype(np.float32)
    arr["scale_1"] = log_scales[:, 1].astype(np.float32)
    arr["scale_2"] = log_scales[:, 2].astype(np.float32)
    arr["rot_0"] = rots[:, 0].astype(np.float32)
    arr["rot_1"] = rots[:, 1].astype(np.float32)
    arr["rot_2"] = rots[:, 2].astype(np.float32)
    arr["rot_3"] = rots[:, 3].astype(np.float32)

    header = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
    ] + [f"property float {name}" for name in prop_names] + ["end_header\n"]

    with path.open("wb") as f:
        f.write("\n".join(header).encode("ascii"))
        arr.tofile(f)
    return path


def load_3dgs_ply(
    ply_path: str | Path,
    max_gaussians: Optional[int] = None,
    min_opacity: float = 0.0,
    voxel_size: Optional[float] = None,
    auto_align_ground: bool = False,
    scale_factor: float = 1.0,
    auto_scale: bool = False,
    target_ceiling_m: float = 2.6,
    up_hint: Optional[Tuple[float, float, float]] = None,
    return_align_info: bool = False,
) -> GaussianScene | Tuple[GaussianScene, Optional[GroundAlignmentInfo]]:
    """Parse a standard 3DGS .ply file (binary_little_endian or ascii) without extra deps.

    Supports large real-world 3DGS scenes (500k~1.5M+ Gaussians) with optional:
    - `auto_align_ground`: RANSAC floor leveling & Z=0 shifting.
    - `voxel_size`: spatially uniform 3D voxel downsampling (preferred over top-k truncation).
    - `max_gaussians`: optional hard budget cap after voxel downsampling.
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
                if tokens[1] == "list":
                    raise ValueError(f"Unsupported list property in vertex element: {line}")
                props.append((tokens[1], tokens[2]))

        ply_to_np = {
            "float": "f4",
            "float32": "f4",
            "double": "f8",
            "float64": "f8",
            "uchar": "u1",
            "uint8": "u1",
            "char": "i1",
            "int8": "i1",
            "short": "i2",
            "int16": "i2",
            "ushort": "u2",
            "uint16": "u2",
            "int": "i4",
            "int32": "i4",
            "uint": "u4",
            "uint32": "u4",
        }

        if fmt == "binary_little_endian":
            dtype = np.dtype([(name, "<" + ply_to_np[ptype]) for ptype, name in props])
            data = np.fromfile(f, dtype=dtype, count=vertex_count)
        elif fmt == "binary_big_endian":
            dtype = np.dtype([(name, ">" + ply_to_np[ptype]) for ptype, name in props])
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

    scene = GaussianScene(means=means, scales=scales, rotations=rots, opacities=opacities, colors=colors)

    align_info: Optional[GroundAlignmentInfo] = None
    if auto_align_ground:
        scene, align_info = align_scene_to_ground(
            scene,
            scale_factor=scale_factor,
            up_hint=up_hint,
        )
    elif scale_factor != 1.0:
        scene = GaussianScene(
            means=scene.means * float(scale_factor),
            scales=scene.scales * float(scale_factor),
            rotations=scene.rotations,
            opacities=scene.opacities,
            colors=scene.colors,
        )

    if auto_scale:
        scene, extra_scale = calibrate_room_scale(scene, target_ceiling_m=target_ceiling_m)
        if align_info is not None:
            align_info.scale_factor *= extra_scale

    if voxel_size is not None and voxel_size > 0.0 and (max_gaussians is None or len(scene.means) > max_gaussians):
        scene = voxel_downsample_scene(
            scene,
            voxel_size=voxel_size,
            min_opacity=min_opacity,
            max_gaussians=max_gaussians,
        )
    else:
        if min_opacity > 0.0:
            keep = scene.opacities >= min_opacity
            scene = GaussianScene(
                means=scene.means[keep],
                scales=scene.scales[keep],
                rotations=scene.rotations[keep],
                opacities=scene.opacities[keep],
                colors=scene.colors[keep],
            )
        if max_gaussians is not None and len(scene.means) > max_gaussians:
            top_idx = np.argpartition(scene.opacities, -max_gaussians)[-max_gaussians:]
            scene = GaussianScene(
                means=scene.means[top_idx],
                scales=scene.scales[top_idx],
                rotations=scene.rotations[top_idx],
                opacities=scene.opacities[top_idx],
                colors=scene.colors[top_idx],
            )

    if return_align_info:
        return scene, align_info
    return scene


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
