"""3DGS + 2D Rover Planning & Control visualization utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import EllipseCollection
from matplotlib.patches import Circle, Polygon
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
    est_states: Optional[np.ndarray] = None       # (T, 3) estimated pose fed to controller
    raw_odom_states: Optional[np.ndarray] = None  # (T, 3) pure uncorrected wheel odometry
    loc_pos_err: Optional[np.ndarray] = None      # (T,) localization ATE ||est - true|| (m)
    raw_odom_err: Optional[np.ndarray] = None     # (T,) raw odometry drift ||raw - true|| (m)


def _draw_2d_gaussians(
    ax: plt.Axes,
    obstacles: ObstacleEllipses2D,
    edge_color: Optional[str] = None,
    alpha_scale: float = 0.65,
) -> None:
    """Render 2D projected Gaussian ellipses cleanly via vectorized EllipseCollection."""
    if len(obstacles.centers) == 0:
        return
    widths = 2.0 * obstacles.axes[:, 0]
    heights = 2.0 * obstacles.axes[:, 1]
    angles = np.degrees(np.arctan2(obstacles.rot_mats[:, 1, 0], obstacles.rot_mats[:, 0, 0]))
    alphas = np.clip(obstacles.opacities * alpha_scale, 0.16, 0.80)

    face_rgba = np.column_stack([obstacles.colors, alphas])
    if edge_color is not None:
        ec = matplotlib.colors.to_rgba(edge_color, alpha=0.85)
        edge_rgba = np.tile(ec, (len(obstacles.centers), 1))
        lw = 0.8
    else:
        edge_rgba = face_rgba
        lw = 0.25

    col = EllipseCollection(
        widths=widths,
        heights=heights,
        angles=angles,
        units="xy",
        offsets=obstacles.centers,
        offset_transform=ax.transData,
        facecolors=face_rgba,
        edgecolors=edge_rgba,
        linewidths=lw,
        zorder=2,
    )
    ax.add_collection(col)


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
    perceived_obstacles: Optional[ObstacleEllipses2D] = None,
    dyn_manager=None,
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
        step_f = max(1, int(np.sum(floor_mask) // 280))
        pts_f = scene.means[floor_mask][::step_f]
        ax3d.scatter(pts_f[:, 0], pts_f[:, 1], pts_f[:, 2], c=scene.colors[floor_mask][::step_f], s=6, alpha=0.35, label="Floor splats (ignored)")
    if np.any(high_mask):
        pts_h = scene.means[high_mask]
        ax3d.scatter(pts_h[:, 0], pts_h[:, 1], pts_h[:, 2], c="#D49A1A", s=12, alpha=0.45, label="Overhead splats (safe)")
    if np.any(obs_mask):
        pts_o = scene.means[obs_mask]
        cols_o = scene.colors[obs_mask]
        step_o = max(1, int(len(pts_o) // 900))
        ax3d.scatter(pts_o[::step_o, 0], pts_o[::step_o, 1], pts_o[::step_o, 2], c=cols_o[::step_o], s=10, alpha=0.80, label="Obstacle band splats")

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
        _draw_2d_gaussians(ax2d, extra_obstacles, edge_color="#B22222", alpha_scale=0.55)
    if perceived_obstacles is not None and len(perceived_obstacles.centers) > 0:
        ax2d.scatter(
            perceived_obstacles.centers[:, 0],
            perceived_obstacles.centers[:, 1],
            color="#00C8FF",
            edgecolors="#004E66",
            linewidths=0.6,
            s=28,
            zorder=6,
            label="Depth perceived",
        )
    if dyn_manager is not None and dyn_manager.count > 0:
        for i, sp in enumerate(dyn_manager.specs):
            ax2d.plot(
                [sp.p_start[0], sp.p_end[0]],
                [sp.p_start[1], sp.p_end[1]],
                "-.",
                color=sp.color,
                linewidth=2.0,
                alpha=0.80,
                zorder=4,
                label="Moving AGV patrol" if i == 0 else None,
            )
            p_mid, _ = sp.state_at(0.0)
            agv_c = Circle(
                (float(p_mid[0]), float(p_mid[1])),
                radius=sp.radius,
                facecolor=sp.color,
                edgecolor="#222222",
                linewidth=1.1,
                alpha=0.55,
                zorder=5,
            )
            ax2d.add_patch(agv_c)

    ax2d.plot(astar_path[:, 0], astar_path[:, 1], "--", color="#666666", linewidth=1.2, alpha=0.8, label="A* raw path", zorder=3)
    ax2d.plot(ref_traj.x, ref_traj.y, "-" if replanned_traj is None else ":", color="#1F77B4", linewidth=3.6 if replanned_traj is None else 2.2, alpha=0.45 if replanned_traj is None else 0.75, label="Initial ref", zorder=4)
    if replanned_traj is not None:
        ax2d.plot(replanned_traj.x, replanned_traj.y, "-", color="#1F77B4", linewidth=3.4, alpha=0.45, label="Replanned detour", zorder=4)
    ax2d.plot(log.states[:, 0], log.states[:, 1], "-", color="#D62728", linewidth=1.7, label="Rover actual", zorder=5)
    if log.raw_odom_states is not None:
        ax2d.plot(
            log.raw_odom_states[:, 0],
            log.raw_odom_states[:, 1],
            "--",
            color="#9467BD",
            linewidth=1.2,
            alpha=0.72,
            label="Raw odom (drifted)",
            zorder=4,
        )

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
    if log.loc_pos_err is not None:
        ax_err.plot(log.t, log.loc_pos_err, color="#E31A8C", linewidth=1.6, label="Loc ATE (est vs true)")
    if log.raw_odom_err is not None and log.loc_pos_err is not None:
        if float(np.max(np.abs(log.raw_odom_err - log.loc_pos_err))) > 0.05:
            ax_err.plot(
                log.t,
                log.raw_odom_err,
                "--",
                color="#9467BD",
                linewidth=1.2,
                alpha=0.75,
                label="Raw Odom Drift (no loc)",
            )
    ax_err.axhline(0.10, color="#FF8C00", linestyle=":", linewidth=1.1, alpha=0.85, label="Tight Margin (0.10 m)")
    ax_err.axhline(0.0, color="#D62728", linestyle="--", linewidth=1.2, label="Collision Boundary (0 m)")
    ax_err.fill_between(log.t, 0.0, log.clearance, where=log.clearance > 0, color="#2CA02C", alpha=0.08)
    ax_err.fill_between(log.t, log.clearance, 0.0, where=log.clearance < 0, color="#D62728", alpha=0.18)

    a_lat = log.u_safe[:, 0] * log.u_safe[:, 1]
    stats_lines = [
        f"Mean/Max CTE: {np.mean(log.cte):.3f} / {np.max(log.cte):.3f} m",
        f"Min Clearance: {np.min(log.clearance):.3f} m",
        f"Max |a_lat|: {np.max(np.abs(a_lat)):.2f} m/s^2",
        f"CBF Active: {int(np.sum(log.cbf_intervened))} / {len(log.t)} steps",
    ]
    if log.loc_pos_err is not None:
        stats_lines.append(f"Mean/Max ATE: {np.mean(log.loc_pos_err):.3f} / {np.max(log.loc_pos_err):.3f} m")
    stats_txt = "\n".join(stats_lines)
    has_raw_drift = (
        log.raw_odom_err is not None
        and log.loc_pos_err is not None
        and float(np.max(np.abs(log.raw_odom_err - log.loc_pos_err))) > 0.05
    )
    ax_err.text(
        0.52 if has_raw_drift else 0.98,
        0.96,
        stats_txt,
        transform=ax_err.transAxes,
        ha="center" if has_raw_drift else "right",
        va="top",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#CCCCCC", alpha=0.90),
    )
    ax_err.set_xlabel("Time (s)")
    ax_err.set_ylabel("Meters (m)")
    ax_err.set_title("Closed-Loop Tracking Error & Gaussian Clearance")
    ax_err.grid(True, linestyle=":", alpha=0.5)
    ax_err.legend(loc="upper left", fontsize=8.0)

    # 4. Bottom-Right: Control Commands (v, omega) & Lateral Acceleration Load
    ax_cmd = fig.add_subplot(2, 2, 4)
    ax_cmd.plot(log.t, log.ref_v, "--", color="#1F77B4", alpha=0.70, label="v_ref (m/s)")
    ax_cmd.plot(log.t, log.u_safe[:, 0], "-", color="#1F77B4", linewidth=1.8, label="v_cmd (m/s)")
    ax_cmd.plot(log.t, log.ref_omega, "--", color="#D62728", alpha=0.70, label="omega_ref (rad/s)")
    ax_cmd.plot(log.t, log.u_safe[:, 1], "-", color="#D62728", linewidth=1.8, label="omega_cmd (rad/s)")
    ax_cmd.plot(log.t, a_lat, "-", color="#7A3EB1", linewidth=1.2, alpha=0.75, label="a_lat = v*w (m/s^2)")
    ax_cmd.axhline(0.85, color="#7A3EB1", linestyle=":", linewidth=0.9, alpha=0.55)
    ax_cmd.axhline(-0.85, color="#7A3EB1", linestyle=":", linewidth=0.9, alpha=0.55)
    if np.any(log.cbf_intervened):
        cbf_t = log.t[log.cbf_intervened]
        ax_cmd.scatter(cbf_t, log.u_safe[log.cbf_intervened, 0], color="#FF8C00", s=18, zorder=5, label="CBF intervened")
    ax_cmd.set_xlabel("Time (s)")
    ax_cmd.set_ylabel("Command / Accel")
    ax_cmd.set_title("Velocity, Angular Rate & Lateral Accel Monitoring")
    ax_cmd.grid(True, linestyle=":", alpha=0.5)
    ax_cmd.legend(loc="best", fontsize=7.6)

    fig.tight_layout(pad=1.6)
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)

    if show:
        plt.show()
    else:
        plt.close(fig)
    return out


def render_fpv_keyframes(
    fpv_rgb: np.ndarray,
    fpv_depth: np.ndarray,
    log: SimulationLog,
    save_path: str | Path,
    max_depth_vis: float = 6.5,
    show: bool = False,
) -> Path:
    """Save a 2x5 keyframe strip of the rover's 3DGS first-person RGB and Depth views."""
    if not show:
        matplotlib.use("Agg", force=True)

    n_frames = len(fpv_rgb)
    key_indices = np.linspace(0, n_frames - 1, 6, dtype=int)

    fig, axes = plt.subplots(2, 6, figsize=(16.5, 5.6), dpi=135)
    fig.patch.set_facecolor("#FAFAFA")

    depth_im = None
    for col, idx in enumerate(key_indices):
        ax_rgb = axes[0, col]
        ax_dep = axes[1, col]

        ax_rgb.imshow(np.clip(fpv_rgb[idx], 0.0, 1.0))
        ax_rgb.set_title(f"t={log.t[idx]:.2f}s | v={log.u_safe[idx, 0]:.2f} m/s", fontsize=9)
        ax_rgb.set_xticks([])
        ax_rgb.set_yticks([])
        if col == 0:
            ax_rgb.set_ylabel("FPV RGB", fontsize=10, fontweight="bold")

        depth_clipped = np.clip(fpv_depth[idx], 0.2, max_depth_vis)
        depth_im = ax_dep.imshow(depth_clipped, cmap="turbo_r", vmin=0.2, vmax=max_depth_vis)
        min_d = float(np.min(fpv_depth[idx]))
        ax_dep.set_title(f"min depth={min_d:.2f} m | clr={log.clearance[idx]:.2f} m", fontsize=8.5)
        ax_dep.set_xticks([])
        ax_dep.set_yticks([])
        if col == 0:
            ax_dep.set_ylabel("FPV Depth (m)", fontsize=10, fontweight="bold")

    if depth_im is not None:
        cbar_ax = fig.add_axes([0.93, 0.11, 0.015, 0.34])
        cbar = fig.colorbar(depth_im, cax=cbar_ax)
        cbar.set_label("Depth (m)", fontsize=9)

    fig.suptitle("3DGS Rover First-Person Camera Feed (RGB & Depth Keyframes)", fontsize=12.5, fontweight="bold")
    fig.subplots_adjust(left=0.04, right=0.91, top=0.84, bottom=0.06, wspace=0.14, hspace=0.30)
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)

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
    fpv_rgb: Optional[np.ndarray] = None,
    fpv_depth: Optional[np.ndarray] = None,
    max_depth_vis: float = 6.5,
    perceived_snapshots: Optional[list] = None,
    dyn_snapshots: Optional[list] = None,
    dyn_colors: Optional[list] = None,
    mppi_pred_snapshots: Optional[list] = None,
    fov_deg: float = 78.0,
    sense_range: float = 2.65,
) -> Path:
    """Save a 2D navigation GIF, optionally paired side-by-side with FPV RGB & Depth."""
    has_fpv = fpv_rgb is not None and fpv_depth is not None
    if has_fpv:
        fig = plt.figure(figsize=(13.5, 5.2), dpi=105)
        gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1.0], height_ratios=[1.0, 1.0], wspace=0.16, hspace=0.26)
        ax = fig.add_subplot(gs[:, 0])
        ax_rgb = fig.add_subplot(gs[0, 1])
        ax_dep = fig.add_subplot(gs[1, 1])
    else:
        fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=110)
        ax_rgb = None
        ax_dep = None

    _draw_2d_gaussians(ax, obstacles)
    if extra_obstacles is not None and len(extra_obstacles.centers) > 0:
        _draw_2d_gaussians(ax, extra_obstacles, edge_color="#B22222", alpha_scale=0.50)

    ax.plot(ref_traj.x, ref_traj.y, "--", color="#1F77B4", linewidth=1.5, alpha=0.75, label="Final Ref")
    ax.scatter([ref_traj.x[0]], [ref_traj.y[0]], color="#2CA02C", s=65, zorder=6)
    ax.scatter([ref_traj.x[-1]], [ref_traj.y[-1]], color="#FF7F0E", s=95, marker="*", zorder=6)

    def _fov_verts(rx: float, ry: float, rth: float) -> np.ndarray:
        half = 0.5 * np.radians(fov_deg)
        angs = np.linspace(rth - half, rth + half, 12)
        arc = np.column_stack([rx + sense_range * np.cos(angs), ry + sense_range * np.sin(angs)])
        return np.vstack([[rx, ry], arc])

    fov_poly = None
    if has_fpv:
        fov_poly = Polygon(
            _fov_verts(log.states[0, 0], log.states[0, 1], log.states[0, 2]),
            closed=True,
            facecolor="#00C8FF",
            edgecolor="#0090B8",
            alpha=0.13,
            linewidth=0.8,
            zorder=3,
        )
        ax.add_patch(fov_poly)

    perc_scatter = ax.scatter([], [], color="#00C8FF", edgecolors="#004E66", linewidths=0.5, s=26, zorder=6, label="Depth perceived")
    mppi_line, = ax.plot([], [], "-", color="#00B84C", linewidth=2.4, alpha=0.85, label="MPPI Lookahead", zorder=7)
    trail_line, = ax.plot([], [], "-", color="#D62728", linewidth=2.2, label="Rover Path", zorder=7)
    rover_body = Circle((log.states[0, 0], log.states[0, 1]), radius=rover_radius, facecolor="#FFD5D5", edgecolor="#D62728", linewidth=1.8, zorder=8)
    ax.add_patch(rover_body)
    heading_line, = ax.plot([], [], "-", color="#8B0000", linewidth=2.2, zorder=9)

    dyn_circles = []
    dyn_vel_lines = []
    if dyn_snapshots is not None and len(dyn_snapshots) > 0:
        c0, v0, r0 = dyn_snapshots[0]
        for mi in range(len(c0)):
            col = dyn_colors[mi] if dyn_colors and mi < len(dyn_colors) else "#00B4D8"
            dc = Circle(
                (float(c0[mi, 0]), float(c0[mi, 1])),
                radius=float(r0[mi]),
                facecolor=col,
                edgecolor="#111111",
                linewidth=1.3,
                alpha=0.85,
                zorder=8,
            )
            ax.add_patch(dc)
            dyn_circles.append(dc)
            vl, = ax.plot([], [], "-", color="#111111", linewidth=1.6, zorder=9)
            dyn_vel_lines.append(vl)

    info_text = ax.text(0.02, 0.96, "", transform=ax.transAxes, va="top", fontsize=9, bbox=dict(boxstyle="round", fc="white", alpha=0.85))

    ax.set_xlim(bounds[0], bounds[1])
    ax.set_ylim(bounds[2], bounds[3])
    ax.set_aspect("equal")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.set_title("2D Rover Navigating Projected 3DGS Scene (Vision-Driven M2)")
    ax.legend(loc="lower right", fontsize=8)

    rgb_im = None
    dep_im = None
    if has_fpv and ax_rgb is not None and ax_dep is not None:
        rgb_im = ax_rgb.imshow(np.clip(fpv_rgb[0], 0.0, 1.0))
        ax_rgb.set_title("First-Person 3DGS RGB Camera")
        ax_rgb.set_xticks([])
        ax_rgb.set_yticks([])

        dep_im = ax_dep.imshow(np.clip(fpv_depth[0], 0.2, max_depth_vis), cmap="turbo_r", vmin=0.2, vmax=max_depth_vis)
        ax_dep.set_title("First-Person Depth Map (m)")
        ax_dep.set_xticks([])
        ax_dep.set_yticks([])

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
        artists = [trail_line, rover_body, heading_line, info_text, perc_scatter, mppi_line]
        if fov_poly is not None:
            fov_poly.set_xy(_fov_verts(x, y, th))
            artists.append(fov_poly)
        if mppi_pred_snapshots is not None and frame_idx < len(mppi_pred_snapshots):
            pred = mppi_pred_snapshots[frame_idx]
            if pred is not None and len(pred) > 0:
                mppi_line.set_data(pred[:, 0], pred[:, 1])
        if dyn_snapshots is not None and frame_idx < len(dyn_snapshots):
            dc_pos, dc_vel, _ = dyn_snapshots[frame_idx]
            for mi, dc in enumerate(dyn_circles):
                px, py = float(dc_pos[mi, 0]), float(dc_pos[mi, 1])
                vx, vy = float(dc_vel[mi, 0]), float(dc_vel[mi, 1])
                dc.center = (px, py)
                dyn_vel_lines[mi].set_data([px, px + 0.6 * vx], [py, py + 0.6 * vy])
                artists.extend([dc, dyn_vel_lines[mi]])
        if perceived_snapshots is not None and frame_idx < len(perceived_snapshots):
            pts = perceived_snapshots[frame_idx]
            if len(pts) > 0:
                perc_scatter.set_offsets(pts)
            else:
                perc_scatter.set_offsets(np.empty((0, 2)))
        if has_fpv and rgb_im is not None and dep_im is not None:
            rgb_im.set_data(np.clip(fpv_rgb[frame_idx], 0.0, 1.0))
            dep_im.set_data(np.clip(fpv_depth[frame_idx], 0.2, max_depth_vis))
            artists.extend([rgb_im, dep_im])
        return tuple(artists)

    anim = FuncAnimation(fig, _update, frames=frame_ids, interval=60, blit=True)
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out, writer="pillow", fps=16)
    plt.close(fig)
    return out
