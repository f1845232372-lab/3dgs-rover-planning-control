"""2D global path planner, collision-safe shortcutting, and time-optimal trajectory generation.

Pipeline:
1. ESDF-guided 8-connected A* search on the 3DGS-projected occupancy grid.
2. Line-of-sight path shortcutting checked against exact 2D Gaussian ellipse clearances.
3. Arc-length CubicSpline smoothing with curvature-aware forward-backward velocity profiling.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import distance_transform_edt

from gaussian_scene import ObstacleEllipses2D


@dataclass
class ReferenceTrajectory:
    """Time-parameterized 2D reference trajectory for closed-loop tracking."""

    t: np.ndarray      # (T,) timestamps in seconds
    x: np.ndarray      # (T,) reference x (m)
    y: np.ndarray      # (T,) reference y (m)
    theta: np.ndarray  # (T,) reference heading (rad, unwrapped)
    v: np.ndarray      # (T,) reference linear velocity (m/s)
    omega: np.ndarray  # (T,) reference angular velocity (rad/s)
    kappa: np.ndarray  # (T,) path curvature (1/m)


def _world_to_grid(pt: Tuple[float, float], xs: np.ndarray, ys: np.ndarray) -> Tuple[int, int]:
    c = int(np.argmin(np.abs(xs - pt[0])))
    r = int(np.argmin(np.abs(ys - pt[1])))
    return r, c


def _nearest_free_cell(sr: int, sc: int, occ_grid: np.ndarray, max_rad: int = 3) -> Tuple[int, int]:
    """Return (sr, sc) if free, or the closest free grid cell within max_rad."""
    if not occ_grid[sr, sc]:
        return sr, sc
    ny, nx = occ_grid.shape
    best = None
    best_d2 = 1e9
    for dr in range(-max_rad, max_rad + 1):
        for dc in range(-max_rad, max_rad + 1):
            nr, nc = sr + dr, sc + dc
            if 0 <= nr < ny and 0 <= nc < nx and not occ_grid[nr, nc]:
                d2 = dr * dr + dc * dc
                if d2 < best_d2:
                    best_d2 = d2
                    best = (nr, nc)
    if best is None:
        raise ValueError("Start position is deep inside an inflated obstacle.")
    return best


def plan_astar(
    start: Tuple[float, float],
    goal: Tuple[float, float],
    occ_grid: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    clearance_weight: float = 0.35,
) -> np.ndarray:
    """Find a collision-free 2D path via ESDF-guided 8-connected A*.

    Uses Euclidean distance transform of `occ_grid` to gently steer paths away
    from sharp obstacle corners, producing safer initial corridors for smoothing.
    """
    ny, nx = occ_grid.shape
    sr, sc = _nearest_free_cell(*_world_to_grid(start, xs, ys), occ_grid)
    gr, gc = _world_to_grid(goal, xs, ys)

    if occ_grid[gr, gc]:
        raise ValueError(f"Goal position {goal} is inside an inflated obstacle.")

    resolution = float(xs[1] - xs[0])
    # Euclidean distance (in meters) from free cells to nearest occupied cell
    edt_m = distance_transform_edt(~occ_grid) * resolution

    neighbors = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, np.sqrt(2.0)),
        (-1, 1, np.sqrt(2.0)),
        (1, -1, np.sqrt(2.0)),
        (1, 1, np.sqrt(2.0)),
    ]

    g_score = np.full((ny, nx), np.inf, dtype=np.float64)
    g_score[sr, sc] = 0.0
    parent: dict[Tuple[int, int], Tuple[int, int]] = {}
    closed = np.zeros((ny, nx), dtype=bool)

    h0 = np.hypot(gr - sr, gc - sc) * resolution
    pq: List[Tuple[float, float, int, int]] = [(h0, 0.0, sr, sc)]

    found = False
    while pq:
        _, g_curr, r, c = heapq.heappop(pq)
        if closed[r, c]:
            continue
        closed[r, c] = True

        if (r, c) == (gr, gc):
            found = True
            break

        for dr, dc, step_scale in neighbors:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < ny and 0 <= nc < nx):
                continue
            if occ_grid[nr, nc] or closed[nr, nc]:
                continue
            # Prevent diagonal corner-cutting across occupied cells
            if dr != 0 and dc != 0 and (occ_grid[r + dr, c] or occ_grid[r, c + dc]):
                continue

            step_dist = step_scale * resolution
            soft_penalty = clearance_weight * step_dist / (edt_m[nr, nc] + 0.15)
            tentative_g = g_curr + step_dist + soft_penalty
            if tentative_g < g_score[nr, nc]:
                g_score[nr, nc] = tentative_g
                parent[(nr, nc)] = (r, c)
                h = np.hypot(gr - nr, gc - nc) * resolution
                heapq.heappush(pq, (tentative_g + h, tentative_g, nr, nc))

    if not found:
        raise RuntimeError("A* failed to find a collision-free path between start and goal.")

    cells: List[Tuple[int, int]] = []
    curr = (gr, gc)
    while curr != (sr, sc):
        cells.append(curr)
        curr = parent[curr]
    cells.append((sr, sc))
    cells.reverse()

    waypoints = np.array([[xs[c], ys[r]] for r, c in cells], dtype=np.float64)
    waypoints[0] = np.asarray(start, dtype=np.float64)
    waypoints[-1] = np.asarray(goal, dtype=np.float64)
    return waypoints


def _segment_is_safe(
    p0: np.ndarray,
    p1: np.ndarray,
    obstacles: ObstacleEllipses2D,
    robot_radius: float,
    margin: float,
    step: float = 0.08,
) -> bool:
    """Check whether straight segment p0->p1 maintains >= margin clearance to all ellipses."""
    return obstacles.segment_has_clearance(p0, p1, robot_radius=robot_radius, min_margin=margin, step=step)


def _segment_hits_grid(
    p0: np.ndarray,
    p1: np.ndarray,
    occ_grid: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    step: float = 0.08,
) -> bool:
    """Fast O(L/step) discrete occupancy pre-check to reject wall-crossing lines instantly."""
    seg_len = float(np.linalg.norm(p1 - p0))
    n_checks = max(2, int(np.ceil(seg_len / step)) + 1)
    alphas = np.linspace(0.0, 1.0, n_checks)
    qx = p0[0] + alphas * (p1[0] - p0[0])
    qy = p0[1] + alphas * (p1[1] - p0[1])
    res = float(xs[1] - xs[0])
    cols = np.clip(np.round((qx - xs[0]) / res).astype(np.int64), 0, len(xs) - 1)
    rows = np.clip(np.round((qy - ys[0]) / res).astype(np.int64), 0, len(ys) - 1)
    return bool(np.any(occ_grid[rows, cols]))


def shortcut_path(
    waypoints: np.ndarray,
    obstacles: ObstacleEllipses2D,
    robot_radius: float,
    safety_margin: float = 0.12,
    max_segment_len: float = 0.85,
    occ_grid: Optional[np.ndarray] = None,
    xs: Optional[np.ndarray] = None,
    ys: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Greedily prune redundant A* waypoints while keeping spline anchors dense enough."""
    if len(waypoints) <= 2:
        return waypoints.copy()

    pruned = [waypoints[0]]
    i = 0
    n = len(waypoints)
    while i < n - 1:
        next_idx = i + 1
        j_hi = min(n - 1, i + 65)
        for j in range(j_hi, i + 1, -1):
            if occ_grid is not None and xs is not None and ys is not None:
                if _segment_hits_grid(waypoints[i], waypoints[j], occ_grid, xs, ys):
                    continue
            if _segment_is_safe(waypoints[i], waypoints[j], obstacles, robot_radius, safety_margin):
                next_idx = j
                break
        pruned.append(waypoints[next_idx])
        i = next_idx

    # Subdivide long straight stretches so cubic spline does not bulge near corners
    dense = [pruned[0]]
    for k in range(len(pruned) - 1):
        p0, p1 = pruned[k], pruned[k + 1]
        dist = float(np.linalg.norm(p1 - p0))
        if dist > max_segment_len:
            n_sub = int(np.ceil(dist / max_segment_len))
            for s in range(1, n_sub):
                dense.append(p0 + (s / n_sub) * (p1 - p0))
        dense.append(p1)

    return np.asarray(dense, dtype=np.float64)


def smooth_and_parameterize(
    waypoints: np.ndarray,
    dt: float = 0.04,
    v_max: float = 1.2,
    a_max: float = 1.0,
    a_lat_max: float = 0.9,
    v_start: float = 0.0,
    init_heading: Optional[float] = None,
    v_end: float = 0.0,
) -> ReferenceTrajectory:
    """Smooth waypoints with CubicSpline and apply curvature-aware velocity profiling.

    Uses a two-pass (forward acceleration + backward deceleration) algorithm over
    arc-length to obey both longitudinal (`a_max`) and lateral (`a_lat_max`) limits.
    """
    if len(waypoints) < 2:
        raise ValueError("Need at least 2 waypoints to build a trajectory.")

    diffs = np.diff(waypoints, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    keep = np.concatenate([[True], seg_lens > 1e-6])
    pts = waypoints[keep]
    if len(pts) < 2:
        pts = waypoints[[0, -1]]

    s_knots = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    total_len = float(s_knots[-1])

    if init_heading is not None:
        cs_x = CubicSpline(s_knots, pts[:, 0], bc_type=((1, float(np.cos(init_heading))), (2, 0.0)))
        cs_y = CubicSpline(s_knots, pts[:, 1], bc_type=((1, float(np.sin(init_heading))), (2, 0.0)))
    else:
        cs_x = CubicSpline(s_knots, pts[:, 0], bc_type="natural")
        cs_y = CubicSpline(s_knots, pts[:, 1], bc_type="natural")

    ds = 0.02
    n_arc = max(20, int(np.ceil(total_len / ds)) + 1)
    s_grid = np.linspace(0.0, total_len, n_arc)
    ds_actual = float(s_grid[1] - s_grid[0])

    dx = cs_x(s_grid, 1)
    dy = cs_y(s_grid, 1)
    ddx = cs_x(s_grid, 2)
    ddy = cs_y(s_grid, 2)

    speed_norm = np.maximum(np.hypot(dx, dy), 1e-6)
    kappa = (dx * ddy - dy * ddx) / (speed_norm ** 3)

    # 1. Speed ceiling from lateral acceleration limit: v^2 * |kappa| <= a_lat_max
    v_prof = np.minimum(v_max, np.sqrt(a_lat_max / (np.abs(kappa) + 1e-5)))
    v_prof[0] = min(float(v_prof[0]), max(0.0, v_start))
    v_prof[-1] = min(float(v_prof[-1]), max(0.0, v_end))

    # 2. Forward acceleration pass
    for i in range(1, n_arc):
        v_reach = np.sqrt(v_prof[i - 1] ** 2 + 2.0 * a_max * ds_actual)
        v_prof[i] = min(v_prof[i], v_reach)

    # 3. Backward deceleration pass
    for i in range(n_arc - 2, -1, -1):
        v_reach = np.sqrt(v_prof[i + 1] ** 2 + 2.0 * a_max * ds_actual)
        v_prof[i] = min(v_prof[i], v_reach)

    # 4. Integrate arc-length -> monotonic timestamps
    v_avg = 0.5 * (v_prof[:-1] + v_prof[1:])
    dt_segs = ds_actual / np.maximum(v_avg, 0.08)
    t_arc = np.concatenate([[0.0], np.cumsum(dt_segs)])

    total_time = float(t_arc[-1])
    t_uniform = np.arange(0.0, total_time + 0.5 * dt, dt)
    if t_uniform[-1] > total_time:
        t_uniform[-1] = total_time

    s_uniform = np.interp(t_uniform, t_arc, s_grid)
    x_ref = cs_x(s_uniform)
    y_ref = cs_y(s_uniform)
    dx_u = cs_x(s_uniform, 1)
    dy_u = cs_y(s_uniform, 1)
    ddx_u = cs_x(s_uniform, 2)
    ddy_u = cs_y(s_uniform, 2)

    theta_ref = np.unwrap(np.arctan2(dy_u, dx_u))
    norm_u = np.maximum(np.hypot(dx_u, dy_u), 1e-6)
    kappa_ref = (dx_u * ddy_u - dy_u * ddx_u) / (norm_u ** 3)
    v_ref = np.interp(s_uniform, s_grid, v_prof)
    omega_ref = v_ref * kappa_ref

    return ReferenceTrajectory(
        t=t_uniform,
        x=x_ref,
        y=y_ref,
        theta=theta_ref,
        v=v_ref,
        omega=omega_ref,
        kappa=kappa_ref,
    )
