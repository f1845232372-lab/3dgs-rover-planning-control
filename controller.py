"""Ground rover kinematic model, trajectory trackers (LQR / Pure Pursuit), and 3DGS CBF-QP safety filter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.optimize import minimize

from gaussian_scene import ObstacleEllipses2D
from planner import ReferenceTrajectory


def wrap_angle(angle: float) -> float:
    """Wrap angle in radians to [-pi, pi]."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


@dataclass
class RoverConfig:
    """Physical and actuator parameters for a 2D differential-drive rover."""

    radius: float = 0.22       # Circular collision footprint radius (m)
    v_max: float = 1.25        # Max forward speed (m/s)
    v_min: float = -0.35       # Max reverse speed (m/s)
    omega_max: float = 2.2     # Max angular velocity (rad/s)
    actuator_tau: float = 0.05 # First-order actuator lag time constant (s)


class DiffDriveRover:
    """Simulated 2D differential-drive ground rover with actuator lag and limits."""

    def __init__(self, init_state: np.ndarray, cfg: RoverConfig) -> None:
        self.state = np.asarray(init_state, dtype=np.float64).copy()  # [x, y, theta]
        self.cfg = cfg
        self.v_act = 0.0
        self.omega_act = 0.0

    def step(
        self,
        v_cmd: float,
        omega_cmd: float,
        dt: float,
        dist_v: float = 0.0,
        dist_omega: float = 0.0,
    ) -> np.ndarray:
        """Advance rover state by `dt` seconds under clipped velocity commands and optional disturbance."""
        v_target = float(np.clip(v_cmd, self.cfg.v_min, self.cfg.v_max))
        w_target = float(np.clip(omega_cmd, -self.cfg.omega_max, self.cfg.omega_max))

        alpha = dt / (self.cfg.actuator_tau + dt) if self.cfg.actuator_tau > 0.0 else 1.0
        self.v_act += alpha * (v_target - self.v_act)
        self.omega_act += alpha * (w_target - self.omega_act)

        v_eff = self.v_act + dist_v
        w_eff = self.omega_act + dist_omega

        x, y, th = self.state
        # Midpoint integration for better accuracy on curved paths
        th_mid = th + 0.5 * w_eff * dt
        x_next = x + v_eff * np.cos(th_mid) * dt
        y_next = y + v_eff * np.sin(th_mid) * dt
        th_next = wrap_angle(th + w_eff * dt)

        self.state = np.array([x_next, y_next, th_next], dtype=np.float64)
        return self.state.copy()


class LQRTracker:
    """Body-frame linearized discrete LQR trajectory tracker with feedforward."""

    def __init__(
        self,
        dt: float,
        q_diag: Tuple[float, float, float] = (14.0, 26.0, 8.0),
        r_diag: Tuple[float, float] = (1.0, 0.8),
    ) -> None:
        self.dt = dt
        self.Q = np.diag(q_diag)
        self.R = np.diag(r_diag)

    def compute_control(
        self,
        state: np.ndarray,
        ref_x: float,
        ref_y: float,
        ref_theta: float,
        ref_v: float,
        ref_omega: float,
    ) -> Tuple[float, float]:
        """Compute nominal (v, omega) tracking control from current state and reference."""
        x, y, th = state
        dx = ref_x - x
        dy = ref_y - y

        # Error expressed in robot body frame
        c, s = np.cos(th), np.sin(th)
        e_x = c * dx + s * dy
        e_y = -s * dx + c * dy
        e_th = wrap_angle(ref_theta - th)
        err = np.array([e_x, e_y, e_th], dtype=np.float64)

        # Keep linearized velocity bounded away from zero so (A_d, B_d) remains controllable
        v_lin = float(np.sign(ref_v) * max(abs(ref_v), 0.20)) if abs(ref_v) > 1e-4 else 0.20

        A_c = np.array(
            [
                [0.0, ref_omega, 0.0],
                [-ref_omega, 0.0, v_lin],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        B_c = np.array(
            [
                [-1.0, 0.0],
                [0.0, 0.0],
                [0.0, -1.0],
            ],
            dtype=np.float64,
        )

        A_d = np.eye(3) + A_c * self.dt
        B_d = B_c * self.dt

        P = solve_discrete_are(A_d, B_d, self.Q, self.R)
        K = np.linalg.solve(self.R + B_d.T @ P @ B_d, B_d.T @ P @ A_d)
        du = -K @ err

        v_cmd = ref_v + float(du[0])
        w_cmd = ref_omega + float(du[1])
        return v_cmd, w_cmd


class PurePursuitTracker:
    """Geometric Pure Pursuit path tracker (baseline for comparison)."""

    def __init__(self, base_lookahead: float = 0.45, k_v: float = 0.25) -> None:
        self.base_lookahead = base_lookahead
        self.k_v = k_v

    def compute_control(
        self,
        state: np.ndarray,
        traj: ReferenceTrajectory,
        nearest_idx: int,
    ) -> Tuple[float, float]:
        """Select a lookahead point along `traj` and compute curvature steering."""
        x, y, th = state
        v_ref = float(traj.v[nearest_idx])
        ld = self.base_lookahead + self.k_v * abs(v_ref)

        target_idx = nearest_idx
        for i in range(nearest_idx, len(traj.x)):
            if np.hypot(traj.x[i] - x, traj.y[i] - y) >= ld:
                target_idx = i
                break
        else:
            target_idx = len(traj.x) - 1

        dx = traj.x[target_idx] - x
        dy = traj.y[target_idx] - y
        dist = float(np.hypot(dx, dy))
        if dist < 1e-4:
            return 0.0, 0.0

        y_local = -np.sin(th) * dx + np.cos(th) * dy
        curvature = 2.0 * y_local / max(dist * dist, 1e-4)

        dist_goal = float(np.hypot(traj.x[-1] - x, traj.y[-1] - y))
        v_cmd = max(v_ref, 0.22) if dist_goal > 0.12 else 0.0
        w_cmd = v_cmd * curvature
        return v_cmd, w_cmd


class GaussianCBFSafetyFilter:
    """Control Barrier Function (CBF-QP) safety filter over 3DGS 2D obstacle ellipses.

    Uses a shifted front control point `p_front = p + l_cbf * [cos(th), sin(th)]`
    so that both linear velocity `v` and angular velocity `omega` appear with
    relative degree 1 in the barrier constraint, enabling active steering around
    Gaussian ellipsoids rather than merely braking.
    """

    def __init__(
        self,
        cfg: RoverConfig,
        l_cbf: float = 0.16,
        gamma: float = 3.5,
        gamma_dyn: float = 2.8,
        activation_dist: float = 0.40,
        safety_buffer: float = 0.025,
        hard_buffer: float = 0.008,
    ) -> None:
        self.cfg = cfg
        self.l_cbf = l_cbf
        self.gamma = gamma
        self.gamma_dyn = gamma_dyn
        self.activation_dist = activation_dist
        self.safety_buffer = safety_buffer
        self.hard_buffer = min(hard_buffer, safety_buffer)
        self.eff_radius = cfg.radius + safety_buffer

    def filter(
        self,
        state: np.ndarray,
        u_nom: Tuple[float, float],
        obstacles: ObstacleEllipses2D,
        u_prev: Optional[Tuple[float, float]] = None,
        dyn_obs: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    ) -> Tuple[float, float, bool, float]:
        """Project nominal command `[v_nom, omega_nom]` onto the CBF-safe control set.

        Uses narrow-corridor symmetry suppression and a heavily penalized soft-buffer slack
        (strictly bounded so the physical hull `cfg.radius + hard_buffer` is never breached)
        to prevent narrow-doorway deadlocks while preserving 0-collision safety.

        Returns:
            v_safe, omega_safe, intervened, min_axle_clearance
        """
        x, y, th = state
        p_axle = np.array([x, y], dtype=np.float64)
        min_axle_clr, _, _ = obstacles.query_clearance_and_grad(
            p_axle, robot_radius=self.cfg.radius, search_margin=0.8
        )

        u0 = np.array(
            [
                np.clip(u_nom[0], self.cfg.v_min, self.cfg.v_max),
                np.clip(u_nom[1], -self.cfg.omega_max, self.cfg.omega_max),
            ],
            dtype=np.float64,
        )

        c, s = np.cos(th), np.sin(th)
        heading = np.array([c, s], dtype=np.float64)
        p_front = p_axle + self.l_cbf * heading
        J = np.array([[c, -self.l_cbf * s], [s, self.l_cbf * c]], dtype=np.float64)

        A_rows = []
        b_rows = []
        slack_scales = []
        closest_h = float("inf")
        closest_n = None
        has_left_wall = False
        has_right_wall = False

        if len(obstacles.centers) > 0 and obstacles.kdtree is not None:
            max_bound = float(np.max(obstacles.bound_radii))
            candidates = obstacles.kdtree.query_ball_point(
                p_front, r=max_bound + self.eff_radius + self.activation_dist
            )
            if candidates:
                idx_arr = np.asarray(candidates, dtype=np.int64)
                dists_f, grads_f = obstacles.batch_distance_and_grad(p_front, idx_arr)
                h_front = dists_f - self.eff_radius

                active = h_front < self.activation_dist
                if np.any(active):
                    act_idx = idx_arr[active]
                    h_act_f = h_front[active]
                    g_act_f = grads_f[active]
                    if len(h_act_f) > 10:
                        order = np.argsort(h_act_f)[:10]
                        act_idx = act_idx[order]
                        h_act_f = h_act_f[order]
                        g_act_f = g_act_f[order]

                    # Detect opposing walls on both sides (narrow gate / doorway)
                    close_mask = h_act_f < 0.24
                    if np.any(close_mask):
                        g_close = g_act_f[close_mask]
                        cross_vals = heading[0] * g_close[:, 1] - heading[1] * g_close[:, 0]
                        has_left_wall = bool(np.any(cross_vals > 0.25))
                        has_right_wall = bool(np.any(cross_vals < -0.25))

                    # Also enforce axle center clearance so rear of chassis never clips while turning
                    dists_a, grads_a = obstacles.batch_distance_and_grad(p_axle, act_idx)
                    h_act_a = dists_a - self.eff_radius

                    A_rows.append(g_act_f @ J)
                    b_rows.append(self.gamma * h_act_f)
                    slack_scales.append(np.ones(len(act_idx), dtype=np.float64))
                    A_rows.append(np.column_stack([grads_a @ heading, np.zeros(len(act_idx))]))
                    b_rows.append(self.gamma * h_act_a)
                    slack_scales.append(np.ones(len(act_idx), dtype=np.float64))

                    c_i = int(np.argmin(h_act_f))
                    if float(h_act_f[c_i]) < closest_h:
                        closest_h = float(h_act_f[c_i])
                        closest_n = g_act_f[c_i]

        # Velocity-aware dynamic CBF constraints: h_dot = g . v_robot - g . v_obs >= -gamma_dyn * h
        if dyn_obs is not None and len(dyn_obs[0]) > 0:
            d_centers, d_vels, d_radii = dyn_obs
            for m in range(len(d_centers)):
                diff_a = p_axle - d_centers[m]
                dist_a = float(np.linalg.norm(diff_a))
                clr_dyn_a = dist_a - (self.cfg.radius + float(d_radii[m]))
                if clr_dyn_a < min_axle_clr:
                    min_axle_clr = clr_dyn_a

                diff_f = p_front - d_centers[m]
                dist_f = float(np.linalg.norm(diff_f))
                h_df = dist_f - (self.eff_radius + float(d_radii[m]))
                if h_df < self.activation_dist + 0.35:
                    g_f = diff_f / max(dist_f, 1e-6)
                    g_a = diff_a / max(dist_a, 1e-6)
                    h_da = dist_a - (self.eff_radius + float(d_radii[m]))
                    A_rows.append((g_f @ J).reshape(1, 2))
                    b_rows.append(np.array([self.gamma_dyn * h_df - float(np.dot(g_f, d_vels[m]))]))
                    slack_scales.append(np.array([0.0], dtype=np.float64))  # Dynamic AGVs stay strictly unrelaxed
                    A_rows.append(np.array([[float(np.dot(g_a, heading)), 0.0]]))
                    b_rows.append(np.array([self.gamma_dyn * h_da - float(np.dot(g_a, d_vels[m]))]))
                    slack_scales.append(np.array([0.0], dtype=np.float64))
                    if h_df < closest_h:
                        closest_h = float(h_df)
                        closest_n = g_f

        if not A_rows:
            return float(u0[0]), float(u0[1]), False, min_axle_clr

        A_ub = np.vstack(A_rows)
        b_ub = np.concatenate(b_rows)
        s_vec = np.concatenate(slack_scales)

        # Fast-path: if nominal control already satisfies all CBF constraints, skip QP
        if np.all(A_ub @ u0 + b_ub >= -1e-6):
            return float(u0[0]), float(u0[1]), False, min_axle_clr

        # Break head-on symmetry in open space, but suppress blind kicks inside narrow two-sided gates
        in_narrow_corridor = has_left_wall and has_right_wall
        u_pref = u0.copy()
        if (not in_narrow_corridor) and closest_n is not None and closest_h < 0.28:
            head_on = float(np.dot(closest_n, heading))
            if head_on < -0.35:
                cross_z = heading[0] * closest_n[1] - heading[1] * closest_n[0]
                steer_dir = 1.0 if cross_z >= 0.0 else -1.0
                u_pref[1] = float(np.clip(u0[1] + 1.25 * steer_dir, -self.cfg.omega_max, self.cfg.omega_max))

        # Soft-buffer slack smoothly relaxes at most (safety_buffer - hard_buffer) on static walls,
        # shrinking linearly to zero as axle clearance approaches hard_buffer so physical hull is never breached.
        relax_dist = float(
            np.clip(min_axle_clr - self.hard_buffer, 0.0, max(0.0, self.safety_buffer - self.hard_buffer))
        )
        allow_slack = (relax_dist > 1e-4) and bool(np.any(s_vec > 0.0))
        delta_max = float(self.gamma * relax_dist) if allow_slack else 0.0

        # Prefer steering smoothly around obstacles without violent single-step yaw snaps
        w_v, w_w = 3.2, 0.36
        w_sw = 0.40 if u_prev is not None else 0.0
        w_ref_prev = float(u_prev[1]) if u_prev is not None else float(u_pref[1])

        if delta_max > 1e-6:
            A_aug = np.column_stack([A_ub, s_vec])
            w_dq, w_dl = 180.0, 1.5
            z0 = np.array([u_pref[0], u_pref[1], 0.0], dtype=np.float64)

            def obj(z: np.ndarray) -> float:
                dv = z[0] - u_pref[0]
                dw = z[1] - u_pref[1]
                dw_prev = z[1] - w_ref_prev
                dl = z[2]
                return 0.5 * (w_v * dv * dv + w_w * dw * dw + w_sw * dw_prev * dw_prev + w_dq * dl * dl) + w_dl * dl

            def jac(z: np.ndarray) -> np.ndarray:
                return np.array(
                    [
                        w_v * (z[0] - u_pref[0]),
                        w_w * (z[1] - u_pref[1]) + w_sw * (z[1] - w_ref_prev),
                        w_dq * z[2] + w_dl,
                    ],
                    dtype=np.float64,
                )

            constraints = {
                "type": "ineq",
                "fun": lambda z: A_aug @ z + b_ub,
                "jac": lambda z: A_aug,
            }
            bounds = [
                (self.cfg.v_min, self.cfg.v_max),
                (-self.cfg.omega_max, self.cfg.omega_max),
                (0.0, delta_max),
            ]
            res = minimize(obj, z0, jac=jac, bounds=bounds, constraints=constraints, method="SLSQP")
            if res.success:
                u_safe = res.x[:2]
            else:
                u_safe = np.array([0.0, u_pref[1]], dtype=np.float64)
        else:
            def obj_hard(u: np.ndarray) -> float:
                dv = u[0] - u_pref[0]
                dw = u[1] - u_pref[1]
                dw_prev = u[1] - w_ref_prev
                return 0.5 * (w_v * dv * dv + w_w * dw * dw + w_sw * dw_prev * dw_prev)

            def jac_hard(u: np.ndarray) -> np.ndarray:
                return np.array(
                    [
                        w_v * (u[0] - u_pref[0]),
                        w_w * (u[1] - u_pref[1]) + w_sw * (u[1] - w_ref_prev),
                    ],
                    dtype=np.float64,
                )

            constraints = {
                "type": "ineq",
                "fun": lambda u: A_ub @ u + b_ub,
                "jac": lambda u: A_ub,
            }
            bounds = [(self.cfg.v_min, self.cfg.v_max), (-self.cfg.omega_max, self.cfg.omega_max)]
            res = minimize(obj_hard, u_pref, jac=jac_hard, bounds=bounds, constraints=constraints, method="SLSQP")
            if res.success:
                u_safe = res.x
            else:
                u_safe = np.array([0.0, u_pref[1]], dtype=np.float64)

        intervened = bool(np.linalg.norm(u_safe - u0) > 1e-3)
        return float(u_safe[0]), float(u_safe[1]), intervened, min_axle_clr


def apply_rate_and_grip_limits(
    u_cmd: Tuple[float, float],
    u_prev: Tuple[float, float],
    dt: float,
    cfg: RoverConfig,
    max_dv_rate: float = 2.8,
    max_dw_rate: float = 6.0,
    a_lat_cap: float = 1.25,
    emergency: bool = False,
) -> Tuple[float, float]:
    """Enforce actuator slew-rate limits and lateral tire-grip ceiling |v * w| <= a_lat_cap.

    Relaxed during emergency close-range braking (`emergency=True`) so safety always wins.
    """
    v_c = float(np.clip(u_cmd[0], cfg.v_min, cfg.v_max))
    w_c = float(np.clip(u_cmd[1], -cfg.omega_max, cfg.omega_max))

    if not emergency:
        dv_max = max_dv_rate * dt
        dw_max = max_dw_rate * dt
        v_c = float(np.clip(v_c, u_prev[0] - dv_max, u_prev[0] + dv_max))
        w_c = float(np.clip(w_c, u_prev[1] - dw_max, u_prev[1] + dw_max))

        # Traction/ESP cap: if cornering load exceeds a_lat_cap, gently trim linear speed
        a_lat_mag = abs(v_c * w_c)
        if a_lat_mag > a_lat_cap and abs(w_c) > 1e-4:
            v_c = float(np.sign(v_c) * min(abs(v_c), a_lat_cap / abs(w_c)))

    return v_c, w_c
