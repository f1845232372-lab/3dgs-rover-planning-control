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


def _add_gaussian_cluster(
    rng: np.random.Generator,
    center: Tuple[float, float, float],
    span: Tuple[float, float, float],
    yaw: float,
    count: int,
    color: Tuple[float, float, float],
    scale_range: Tuple[float, float],
    means_list: list,
    scales_list: list,
    rots_list: list,
    opacities_list: list,
    colors_list: list,
) -> None:
    """Populate a structured obstacle (wall, table, box, pillar) with anisotropic 3D Gaussians."""
    local_pts = rng.uniform(-0.5, 0.5, size=(count, 3)) * np.asarray(span, dtype=np.float64)
    c_y, s_y = np.cos(yaw), np.sin(yaw)
    rot_z = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]])
    world_pts = local_pts @ rot_z.T + np.asarray(center, dtype=np.float64)

    base_s = rng.uniform(scale_range[0], scale_range[1], size=(count, 3))
    # Align dominant Gaussian anisotropy roughly along obstacle shape
    scales = base_s * np.clip(np.asarray(span) / max(span), 0.35, 1.0)
    scales = np.maximum(scales, 0.05)

    yaws = yaw + rng.normal(0.0, 0.08, size=count)
    rots = np.array([yaw_to_quat(float(a)) for a in yaws])
    opacities = rng.uniform(0.82, 0.99, size=count)
    jitter = rng.normal(0.0, 0.05, size=(count, 3))
    cols = np.clip(np.asarray(color)[None, :] + jitter, 0.0, 1.0)

    means_list.append(world_pts)
    scales_list.append(scales)
    rots_list.append(rots)
    opacities_list.append(opacities)
    colors_list.append(cols)


def create_demo_3dgs_scene(seed: int = 42) -> GaussianScene:
    """Create a realistic synthetic 3DGS indoor courtyard scene (12m x 10m).

    Includes:
    - Ground floor Gaussians near z = 0 (must be filtered out by rover height band).
    - Overhead beam/arch Gaussians near z = 2.0m (rover fits safely underneath!).
    - Low-opacity floating noise Gaussians ("floaters") that must be pruned.
    - Solid anisotropic walls, pillars, crates, and angled barriers.
    """
    rng = np.random.default_rng(seed)
    means_l, scales_l, rots_l, opac_l, cols_l = [], [], [], [], []

    # 1. Floor surface (flat disc Gaussians at z ~ -0.02, ignored by obstacle height slice)
    n_floor = 450
    floor_xy = rng.uniform([0.0, 0.0], [12.0, 10.0], size=(n_floor, 2))
    floor_z = rng.normal(-0.02, 0.01, size=(n_floor, 1))
    means_l.append(np.hstack([floor_xy, floor_z]))
    scales_l.append(np.column_stack([rng.uniform(0.25, 0.55, (n_floor, 2)), np.full(n_floor, 0.015)]))
    rots_l.append(np.array([yaw_to_quat(float(a)) for a in rng.uniform(0, np.pi, n_floor)]))
    opac_l.append(rng.uniform(0.75, 0.95, n_floor))
    cols_l.append(np.clip(np.array([0.82, 0.80, 0.76]) + rng.normal(0, 0.04, (n_floor, 3)), 0, 1))

    # 2. Angled walls & corridor baffles
    obstacles = [
        # (center_xyz, span_xyz, yaw_rad, count, rgb, scale_range)
        ((3.2, 3.2, 0.55), (0.35, 4.2, 1.1), 0.15, 55, (0.72, 0.34, 0.28), (0.14, 0.24)),
        ((6.4, 6.6, 0.55), (0.35, 4.4, 1.1), -0.22, 55, (0.28, 0.48, 0.68), (0.14, 0.24)),
        ((5.0, 2.1, 0.40), (1.3, 1.0, 0.8), 0.45, 35, (0.78, 0.56, 0.22), (0.12, 0.20)),
        ((8.4, 3.0, 0.50), (1.5, 0.9, 1.0), -0.55, 40, (0.32, 0.62, 0.44), (0.12, 0.20)),
        ((9.3, 7.2, 0.55), (1.1, 1.1, 1.1), 0.20, 35, (0.58, 0.36, 0.66), (0.12, 0.20)),
        ((2.1, 7.6, 0.50), (1.4, 1.1, 1.0), 0.70, 35, (0.70, 0.42, 0.28), (0.12, 0.20)),
        ((7.2, 4.5, 0.45), (0.75, 0.75, 0.9), 0.0, 25, (0.85, 0.32, 0.32), (0.12, 0.18)),
    ]
    for center, span, yaw, count, col, s_range in obstacles:
        _add_gaussian_cluster(rng, center, span, yaw, count, col, s_range, means_l, scales_l, rots_l, opac_l, cols_l)

    # 3. Overhead archway beam at z = 2.0m (above rover height, demonstrates 3D height filtering)
    _add_gaussian_cluster(
        rng,
        (6.0, 5.0, 2.05),
        (0.5, 6.0, 0.35),
        0.0,
        40,
        (0.50, 0.50, 0.55),
        (0.15, 0.25),
        means_l,
        scales_l,
        rots_l,
        opac_l,
        cols_l,
    )

    # 4. Low-opacity reconstruction floaters near path (should be filtered by opacity threshold)
    n_floaters = 25
    means_l.append(rng.uniform([1.5, 1.5, 0.15], [10.5, 8.5, 0.8], size=(n_floaters, 3)))
    scales_l.append(rng.uniform(0.08, 0.20, size=(n_floaters, 3)))
    rots_l.append(np.array([yaw_to_quat(float(a)) for a in rng.uniform(0, np.pi, n_floaters)]))
    opac_l.append(rng.uniform(0.02, 0.12, size=n_floaters))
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
