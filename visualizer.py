"""3DGS + 2D Rover Planning & Control visualization utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Ellipse
import numpy as np

from gaussian_scene import GaussianScene, ObstacleEllipses2D
from planner import ReferenceTrajectory

# Configure fonts cleanly so English & common CJK labels render without warnings when available
plt.rcParams["axes.unicode_minus"] = False


@dataclass
class SimulationLog:
    """Recorded closed-loop simulation telemetry."""

    t: np.ndarray
    states: np.ndarray          # (T, 3) [x, y, theta]
    u_nom: np.ndarray           # (T, 2) [v_nom, omega_nom]
    u_safe: np.ndarray          # (T, 2) [v_safe, omega_safe]
    ref_v: np.ndarray           # (T,)
    ref_omega: np.ndarray       # (T,)
    cte: np.ndarray             # (T,) cross-track / position error to nearest ref (m)
    clearance: np.ndarray       # (T,) min Euclidean clearance to 3DGS obstacles (m)
    cbf_intervened: np.ndarray  # (T,) bool


def _draw_2d_gaussians(
    ax: plt.Axes,
    obstacles: ObstacleEllipses2D,
    edge_color: Optional[str] = None,
    alpha_scale: float = 0.55,
) -> None:
    """Render 2D projected Gaussian ellipses onto a Matplotlib Axes."""
    for idx in range(len(obstacles.centers)):
        cx, cy = obstacles.centers[idx]
        e0, e1 = obstacles.axes[idx]
        R = obstacles.rot_mats[idx]
        angle_deg = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
        alpha = float(np.clip(obstacles.opacities[idx] * alpha_scale, 0.12, 0.75))
        patch = Ellipse(
            xy=(cx, cy),
            width=2.0 * e0,
            height=2.0 * e1,
            angle=angle_deg,
            facecolor=obstacles.colors[idx],
            edgecolor=edge_color if edge_color else obstacles.colors[idx],
            linewidth=0.6 if edge_color else 0.3,
            alpha=alpha,
            zorder=2,
        )
        ax.add_patch(patch)


def render_dashboard(
    scene: GaussianScene,
    obstacles: ObstacleEllipses2D,
    extra_obstacles: Optional[ObstacleEllipses2D],
    astar_path: np.ndarray,
    ref_traj: ReferenceTrajectory,
    log: SimulationLog,
    rover_radius: float,
    bounds: Tuple[float, float, float, float],
    z_band: Tuple[float, float],
    save_path: str | Path,
    replanned_traj: Optional[ReferenceTrajectory] = None,
    show: bool = False,
) -> Path:
    """Create a 2x2 dashboard showing 3DGS scene, 2D plan/control, CTE/clearance, and commands."""
    if not show:
        matplotlib.use("Agg", force=True)

    fig = plt.figure(figsize=(14, 10), dpi=130)
    fig.patch.set_facecolor("#FAFAFA")

    # 1. Top-Left: 3DGS Point & Height-Band Scene + Rover 3D Path
    ax3d = fig.add_subplot(2, 2, 1, projection="3d")
    z_vals = scene.means[:, 2]
    floor_mask = z_vals < z_band[0]
    high_mask = z_vals > z_band[1]
    obs_mask = (~floor_mask) & (~high_mask) & (scene.opacities >= 0.25)

    if np.any(floor_mask):
        step_f = max(1, int(np.sum(floor_mask) // 250))
        pts_f = scene.means[floor_mask][::step_f]
        ax3d.scatter(pts_f[:, 0], pts_f[:, 1], pts_f[:, 2], c="#C8C4BC", s=8, alpha=0.25, label="Floor splats (ignored)")
    if np.any(high_mask):
        pts_h = scene.means[high_mask]
        ax3d.scatter(pts_h[:, 0], pts_h[:, 1], pts_h[:, 2], c="#88929E", s=14, alpha=0.22, label="Overhead splats (safe)")
    if np.any(obs_mask):
        pts_o = scene.means[obs_mask]
        cols_o = scene.colors[obs_mask]
        ax3d.scatter(pts_o[:, 0], pts_o[:, 1], pts_o[:, 2], c=cols_o, s=22, alpha=0.82, label="Obstacle band splats")

    ax3d.plot(log.states[:, 0], log.states[:, 1], np.full(len(log.states), 0.06), color="#D62728", linewidth=2.3, label="Rover 3D path")
    ax3d.scatter([ref_traj.x[0]], [ref_traj.y[0]], [0.08], color="#2CA02C", s=65, marker="o", label="Start")
    ax3d.scatter([ref_traj.x[-1]], [ref_traj.y[-1]], [0.08], color="#FF7F0E", s=80, marker="*", label="Goal")
    ax3d.set_xlim(bounds[0], bounds[1])
    ax3d.set_ylim(bounds[2], bounds[3])
    ax3d.set_zlim(-0.1, 2.5)
    ax3d.set_xlabel("X (m)")
    ax3d.set_ylabel("Y (m)")
    ax3d.set_zlabel("Z (m)")
    ax3d.set_title("3DGS Scene & Height-Filtered Rover Navigation")
    ax3d.view_init(elev=30, azim=-55)
    ax3d.legend(loc="upper left", fontsize=7.5, framealpha=0.85)

    # 2. Top-Right: 2D Projected Gaussian Ellipses + A* / Spline / Executed Path
    ax2d = fig.add_subplot(2, 2, 2)
    _draw_2d_gaussians(ax2d, obstacles)
    if extra_obstacles is not None and len(extra_obstacles.centers) > 0:
        _draw_2d_gaussians(ax2d, extra_obstacles, edge_color="#B22222", alpha_scale=0.85)

    ax2d.plot(astar_path[:, 0], astar_path[:, 1], "--", color="#666666", linewidth=1.2, alpha=0.8, label="A* raw path", zorder=3)
    ax2d.plot(ref_traj.x, ref_traj.y, "-" if replanned_traj is None else ":", color="#1F77B4", linewidth=1.8, alpha=0.85, label="Initial ref", zorder=4)
    if replanned_traj is not None:
        ax2d.plot(replanned_traj.x, replanned_traj.y, "-", color="#1F77B4", linewidth=1.8, alpha=0.9, label="Replanned detour", zorder=4)
    ax2d.plot(log.states[:, 0], log.states[:, 1], "-", color="#D62728", linewidth=2.2, label="Rover actual", zorder=5)

    # Highlight segments where CBF safety filter intervened
    if np.any(log.cbf_intervened):
        idx_cbf = log.cbf_intervened
        ax2d.scatter(
            log.states[idx_cbf, 0],
            log.states[idx_cbf, 1],
            color="#FF8C00",
            s=18,
            zorder=6,
            label="CBF-QP active",
        )

    # Draw rover footprint snapshots along the trajectory
    snap_indices = np.linspace(0, len(log.states) - 1, 6, dtype=int)
    for k in snap_indices:
        rx, ry, rth = log.states[k]
        fp = Circle((rx, ry), radius=rover_radius, facecolor="none", edgecolor="#D62728", linewidth=1.0, alpha=0.55, zorder=6)
        ax2d.add_patch(fp)
        ax2d.arrow(
            rx,
            ry,
            0.30 * np.cos(rth),
            0.30 * np.sin(rth),
            head_width=0.09,
            head_length=0.09,
            fc="#D62728",
            ec="#D62728",
            alpha=0.75,
            zorder=7,
        )

    ax2d.scatter([ref_traj.x[0]], [ref_traj.y[0]], color="#2CA02C", s=70, zorder=8, label="Start")
    ax2d.scatter([ref_traj.x[-1]], [ref_traj.y[-1]], color="#FF7F0E", s=110, marker="*", zorder=8, label="Goal")
    ax2d.set_xlim(bounds[0], bounds[1])
    ax2d.set_ylim(bounds[2], bounds[3])
    ax2d.set_aspect("equal")
    ax2d.grid(True, linestyle=":", alpha=0.5)
    ax2d.set_xlabel("X (m)")
    ax2d.set_ylabel("Y (m)")
    ax2d.set_title("2D Gaussian Ellipses Projection & Planning/Control")
    ax2d.legend(loc="upper left", fontsize=7.5, framealpha=0.88)

    # 3. Bottom-Left: Tracking Error & Minimum Clearance to 3DGS Ellipses
    ax_err = fig.add_subplot(2, 2, 3)
    ax_err.plot(log.t, log.cte, color="#1F77B4", linewidth=1.8, label="Tracking Error (m)")
    ax_err.plot(log.t, log.clearance, color="#2CA02C", linewidth=1.8, label="Min Obstacle Clearance (m)")
    ax_err.axhline(0.0, color="#D62728", linestyle="--", linewidth=1.2, label="Collision Boundary (0 m)")
    ax_err.fill_between(log.t, 0.0, log.clearance, where=log.clearance > 0, color="#2CA02C", alpha=0.08)
    ax_err.set_xlabel("Time (s)")
    ax_err.set_ylabel("Meters (m)")
    ax_err.set_title("Closed-Loop Tracking Error & Gaussian Clearance")
    ax_err.grid(True, linestyle=":", alpha=0.5)
    ax_err.legend(loc="best", fontsize=8.5)

    # 4. Bottom-Right: Control Commands (v and omega)
    ax_cmd = fig.add_subplot(2, 2, 4)
    ax_cmd.plot(log.t, log.ref_v, "--", color="#1F77B4", alpha=0.75, label="v_ref (m/s)")
    ax_cmd.plot(log.t, log.u_safe[:, 0], "-", color="#1F77B4", linewidth=1.8, label="v_cmd (m/s)")
    ax_cmd.plot(log.t, log.ref_omega, "--", color="#D62728", alpha=0.75, label="omega_ref (rad/s)")
    ax_cmd.plot(log.t, log.u_safe[:, 1], "-", color="#D62728", linewidth=1.8, label="omega_cmd (rad/s)")
    if np.any(log.cbf_intervened):
        cbf_t = log.t[log.cbf_intervened]
        ax_cmd.scatter(cbf_t, log.u_safe[log.cbf_intervened, 0], color="#FF8C00", s=18, zorder=5, label="CBF intervened")
    ax_cmd.set_xlabel("Time (s)")
    ax_cmd.set_ylabel("Command")
    ax_cmd.set_title("Velocity & Angular Rate Tracking")
    ax_cmd.grid(True, linestyle=":", alpha=0.5)
    ax_cmd.legend(loc="best", fontsize=8)

    fig.tight_layout(pad=1.6)
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)

    if show:
        plt.show()
    else:
        plt.close(fig)
    return out


def save_animation_gif(
    obstacles: ObstacleEllipses2D,
    extra_obstacles: Optional[ObstacleEllipses2D],
    ref_traj: ReferenceTrajectory,
    log: SimulationLog,
    rover_radius: float,
    bounds: Tuple[float, float, float, float],
    save_path: str | Path,
    stride: int = 3,
) -> Path:
    """Save a lightweight 2D animated GIF of the rover navigating 3DGS obstacles."""
    fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=110)
    _draw_2d_gaussians(ax, obstacles)
    if extra_obstacles is not None and len(extra_obstacles.centers) > 0:
        _draw_2d_gaussians(ax, extra_obstacles, edge_color="#B22222", alpha_scale=0.85)

    ax.plot(ref_traj.x, ref_traj.y, "--", color="#1F77B4", linewidth=1.5, alpha=0.75, label="Smoothed Ref")
    ax.scatter([ref_traj.x[0]], [ref_traj.y[0]], color="#2CA02C", s=65, zorder=6)
    ax.scatter([ref_traj.x[-1]], [ref_traj.y[-1]], color="#FF7F0E", s=95, marker="*", zorder=6)

    trail_line, = ax.plot([], [], "-", color="#D62728", linewidth=2.2, label="Rover Path", zorder=7)
    rover_body = Circle((log.states[0, 0], log.states[0, 1]), radius=rover_radius, facecolor="#FFD5D5", edgecolor="#D62728", linewidth=1.8, zorder=8)
    ax.add_patch(rover_body)
    heading_line, = ax.plot([], [], "-", color="#8B0000", linewidth=2.2, zorder=9)
    info_text = ax.text(0.02, 0.96, "", transform=ax.transAxes, va="top", fontsize=9, bbox=dict(boxstyle="round", fc="white", alpha=0.85))

    ax.set_xlim(bounds[0], bounds[1])
    ax.set_ylim(bounds[2], bounds[3])
    ax.set_aspect("equal")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.set_title("2D Rover Navigating Projected 3DGS Scene")
    ax.legend(loc="lower right", fontsize=8)

    frame_ids = list(range(0, len(log.states), stride))
    if frame_ids[-1] != len(log.states) - 1:
        frame_ids.append(len(log.states) - 1)

    def _update(frame_idx: int):
        x, y, th = log.states[frame_idx]
        trail_line.set_data(log.states[: frame_idx + 1, 0], log.states[: frame_idx + 1, 1])
        rover_body.center = (x, y)
        heading_line.set_data([x, x + 0.35 * np.cos(th)], [y, y + 0.35 * np.sin(th)])
        cbf_tag = " [CBF ACTIVE]" if log.cbf_intervened[frame_idx] else ""
        info_text.set_text(
            f"t = {log.t[frame_idx]:.2f}s | v = {log.u_safe[frame_idx, 0]:.2f} m/s | clr = {log.clearance[frame_idx]:.2f} m{cbf_tag}"
        )
        return trail_line, rover_body, heading_line, info_text

    anim = FuncAnimation(fig, _update, frames=frame_ids, interval=60, blit=True)
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out, writer="pillow", fps=16)
    plt.close(fig)
    return out
