"""Entry script for the 2D ground rover navigation & control simulation in a 3DGS scene."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from controller import (
    DiffDriveRover,
    GaussianCBFSafetyFilter,
    LQRTracker,
    PurePursuitTracker,
    RoverConfig,
)
from gaussian_scene import (
    GaussianScene,
    ObstacleEllipses2D,
    create_demo_3dgs_scene,
    load_3dgs_ply,
    project_to_2d_obstacles,
    rasterize_occupancy_grid,
    yaw_to_quat,
)
from planner import plan_astar, shortcut_path, smooth_and_parameterize
from visualizer import SimulationLog, render_dashboard, save_animation_gif


def build_unmapped_obstacle_near_path(ref_x: np.ndarray, ref_y: np.ndarray) -> ObstacleEllipses2D:
    """Create a small unmapped Gaussian obstacle cluster along the planned trajectory.

    Used with `--unmapped-obstacle` to demonstrate real-time CBF-QP obstacle avoidance
    when a newly observed obstacle is absent from the global A* map.
    """
    mid = int(0.48 * len(ref_x))
    cx, cy = float(ref_x[mid]), float(ref_y[mid])
    extra_scene = GaussianScene(
        means=np.array([[cx, cy, 0.45], [cx + 0.14, cy - 0.10, 0.45]], dtype=np.float64),
        scales=np.array([[0.16, 0.12, 0.35], [0.13, 0.13, 0.35]], dtype=np.float64),
        rotations=np.array([yaw_to_quat(0.4), yaw_to_quat(-0.3)], dtype=np.float64),
        opacities=np.array([0.96, 0.94], dtype=np.float64),
        colors=np.array([[0.95, 0.15, 0.15], [0.90, 0.25, 0.10]], dtype=np.float64),
    )
    return project_to_2d_obstacles(extra_scene, z_min=0.05, z_max=1.25, min_opacity=0.25)


def merge_obstacles(base: ObstacleEllipses2D, extra: Optional[ObstacleEllipses2D]) -> ObstacleEllipses2D:
    """Combine base 3DGS obstacles with optional unmapped obstacles into one KD-Tree."""
    if extra is None or len(extra.centers) == 0:
        return base
    from scipy.spatial import cKDTree

    centers = np.vstack([base.centers, extra.centers])
    return ObstacleEllipses2D(
        centers=centers,
        axes=np.vstack([base.axes, extra.axes]),
        rot_mats=np.vstack([base.rot_mats, extra.rot_mats]),
        opacities=np.concatenate([base.opacities, extra.opacities]),
        colors=np.vstack([base.colors, extra.colors]),
        bound_radii=np.concatenate([base.bound_radii, extra.bound_radii]),
        kdtree=cKDTree(centers),
    )


def run_simulation(
    ply_path: Optional[str] = None,
    controller_name: str = "lqr",
    use_cbf: bool = True,
    add_unmapped_obstacle: bool = False,
    init_offset: bool = False,
    make_gif: bool = False,
    show: bool = False,
) -> Tuple[SimulationLog, Path]:
    """Run the full 3DGS projection -> A* -> spline -> closed-loop tracking pipeline."""
    # 1. Load or generate 3DGS scene
    if ply_path:
        scene = load_3dgs_ply(ply_path, max_gaussians=15000)
        x_lo, y_lo = np.min(scene.means[:, :2], axis=0) - 0.5
        x_hi, y_hi = np.max(scene.means[:, :2], axis=0) + 0.5
        bounds = (float(x_lo), float(x_hi), float(y_lo), float(y_hi))
        start = (float(x_lo + 0.8), float(y_lo + 0.8))
        goal = (float(x_hi - 0.8), float(y_hi - 0.8))
    else:
        scene = create_demo_3dgs_scene(seed=42)
        bounds = (0.0, 12.0, 0.0, 10.0)
        start = (1.0, 1.2)
        goal = (10.8, 8.6)

    rover_cfg = RoverConfig()
    z_band = (0.05, 1.25)

    # 2. Project 3DGS to 2D Gaussian obstacle ellipses + rasterize occupancy grid
    t0 = time.perf_counter()
    obstacles_2d = project_to_2d_obstacles(
        scene,
        z_min=z_band[0],
        z_max=z_band[1],
        min_opacity=0.25,
        n_sigma=2.0,
    )
    occ_grid, xs, ys = rasterize_occupancy_grid(
        obstacles_2d,
        bounds=bounds,
        resolution=0.10,
        robot_radius=rover_cfg.radius,
    )

    # 3. Global path planning + collision-safe shortcutting + time parameterization
    dt = 0.04
    astar_path = plan_astar(start, goal, occ_grid, xs, ys)
    pruned_path = shortcut_path(astar_path, obstacles_2d, robot_radius=rover_cfg.radius, safety_margin=0.12)
    ref_traj = smooth_and_parameterize(pruned_path, dt=dt, v_max=1.15, a_max=0.95, a_lat_max=0.85)
    plan_ms = (time.perf_counter() - t0) * 1000.0

    # Optional unmapped obstacle to showcase reactive CBF-QP avoidance + local replanning
    extra_obs = build_unmapped_obstacle_near_path(ref_traj.x, ref_traj.y) if add_unmapped_obstacle else None
    runtime_obstacles = merge_obstacles(obstacles_2d, extra_obs)
    initial_ref_traj = ref_traj

    # 4. Closed-loop control simulation
    init_theta = float(ref_traj.theta[0])
    init_state = np.array([start[0], start[1], init_theta], dtype=np.float64)
    if init_offset:
        init_state += np.array([0.0, 0.28, -0.35], dtype=np.float64)

    rover = DiffDriveRover(init_state, rover_cfg)
    lqr = LQRTracker(dt=dt)
    pure_pursuit = PurePursuitTracker()
    cbf = GaussianCBFSafetyFilter(rover_cfg)

    max_steps = len(ref_traj.t) + 220
    states = []
    u_nom_list = []
    u_safe_list = []
    ref_v_log = []
    ref_w_log = []
    cte_list = []
    clr_list = []
    cbf_flags = []

    ctrl_time_total = 0.0
    progress_idx = 0
    traj_step_offset = 0
    replanned = False
    cbf_streak = 0

    for k in range(max_steps):
        states.append(rover.state.copy())

        # Local-window nearest reference point to prevent jumping across loops and allow clean detours
        win_lo = max(0, progress_idx - 10)
        win_hi = min(len(ref_traj.t), progress_idx + 40)
        dists_win = np.hypot(ref_traj.x[win_lo:win_hi] - rover.state[0], ref_traj.y[win_lo:win_hi] - rover.state[1])
        nearest_idx = win_lo + int(np.argmin(dists_win))
        progress_idx = max(progress_idx, nearest_idx)

        cte_list.append(float(dists_win[nearest_idx - win_lo]))

        # Time-paced target capped near actual progress so detours never lose the reference carrot
        ref_idx = min(k - traj_step_offset, len(ref_traj.t) - 1)
        target_idx = min(max(ref_idx, nearest_idx), min(nearest_idx + 12, len(ref_traj.t) - 1))
        rv = float(ref_traj.v[target_idx])
        rw = float(ref_traj.omega[target_idx])
        dist_goal = float(np.hypot(rover.state[0] - goal[0], rover.state[1] - goal[1]))
        if target_idx == len(ref_traj.t) - 1 and dist_goal > 0.10:
            rv = max(rv, 0.30)
        ref_v_log.append(rv)
        ref_w_log.append(rw)

        t_ctrl_start = time.perf_counter()
        if controller_name == "lqr":
            u_nom = lqr.compute_control(
                rover.state,
                float(ref_traj.x[target_idx]),
                float(ref_traj.y[target_idx]),
                float(ref_traj.theta[target_idx]),
                rv,
                rw,
            )
        elif controller_name == "pure_pursuit":
            u_nom = pure_pursuit.compute_control(rover.state, ref_traj, nearest_idx)
        else:
            raise ValueError(f"Unknown controller: {controller_name}")

        if use_cbf:
            v_s, w_s, intervened, min_clr = cbf.filter(rover.state, u_nom, runtime_obstacles)
        else:
            min_clr, _, _ = runtime_obstacles.query_clearance_and_grad(
                rover.state[:2], robot_radius=rover_cfg.radius
            )
            v_s, w_s, intervened = u_nom[0], u_nom[1], False
        ctrl_time_total += time.perf_counter() - t_ctrl_start

        u_nom_list.append(u_nom)
        u_safe_list.append((v_s, w_s))
        clr_list.append(min_clr)
        cbf_flags.append(intervened)

        rover.step(v_s, w_s, dt)

        # Online local replanning: if CBF shields against an unmapped obstacle, replan a clean detour
        cbf_streak = (cbf_streak + 1) if intervened else 0
        if use_cbf and (extra_obs is not None) and (not replanned) and cbf_streak >= 8:
            extra_grid, _, _ = rasterize_occupancy_grid(
                extra_obs, bounds=bounds, resolution=0.10, robot_radius=rover_cfg.radius
            )
            occ_updated = occ_grid | extra_grid
            re_astar = plan_astar((float(rover.state[0]), float(rover.state[1])), goal, occ_updated, xs, ys)
            re_pruned = shortcut_path(re_astar, runtime_obstacles, robot_radius=rover_cfg.radius, safety_margin=0.10)
            ref_traj = smooth_and_parameterize(
                re_pruned,
                dt=dt,
                v_max=1.15,
                a_max=0.95,
                a_lat_max=0.85,
                v_start=max(0.15, rover.v_act),
                init_heading=float(rover.state[2]),
            )
            progress_idx = 0
            traj_step_offset = k + 1
            replanned = True
            print(f"[Online Replan] Unmapped obstacle detected at t={k * dt:.2f}s -> replanned detour cleanly.")

        if target_idx == len(ref_traj.t) - 1 and dist_goal < 0.06 and abs(rover.v_act) < 0.08:
            break

    n_steps = len(states)
    t_arr = np.arange(n_steps, dtype=np.float64) * dt
    states_arr = np.asarray(states, dtype=np.float64)
    u_nom_arr = np.asarray(u_nom_list, dtype=np.float64)
    u_safe_arr = np.asarray(u_safe_list, dtype=np.float64)
    cte_arr = np.asarray(cte_list, dtype=np.float64)
    clr_arr = np.asarray(clr_list, dtype=np.float64)
    cbf_arr = np.asarray(cbf_flags, dtype=bool)

    log = SimulationLog(
        t=t_arr,
        states=states_arr,
        u_nom=u_nom_arr,
        u_safe=u_safe_arr,
        ref_v=np.asarray(ref_v_log, dtype=np.float64),
        ref_omega=np.asarray(ref_w_log, dtype=np.float64),
        cte=cte_arr,
        clearance=clr_arr,
        cbf_intervened=cbf_arr,
    )

    out_png = render_dashboard(
        scene=scene,
        obstacles=obstacles_2d,
        extra_obstacles=extra_obs,
        astar_path=astar_path,
        ref_traj=initial_ref_traj,
        replanned_traj=ref_traj if replanned else None,
        log=log,
        rover_radius=rover_cfg.radius,
        bounds=bounds,
        z_band=z_band,
        save_path=Path("outputs") / "simulation_summary.png",
        show=show,
    )

    gif_path = None
    if make_gif:
        gif_path = save_animation_gif(
            obstacles=obstacles_2d,
            extra_obstacles=extra_obs,
            ref_traj=ref_traj,
            log=log,
            rover_radius=rover_cfg.radius,
            bounds=bounds,
            save_path=Path("outputs") / "rover_3dgs_nav.gif",
        )

    final_dist = float(np.hypot(states_arr[-1, 0] - goal[0], states_arr[-1, 1] - goal[1]))
    avg_ctrl_ms = (ctrl_time_total / n_steps) * 1000.0
    print("=== 3DGS 2D Rover Planning & Control Summary ===")
    print(f"Total 3D Gaussians   : {len(scene.means)} -> Active 2D obstacles: {len(obstacles_2d.centers)}")
    print(f"Controller / CBF     : {controller_name.upper()} | CBF-QP={'ON' if use_cbf else 'OFF'}")
    print(f"Planning Time        : {plan_ms:.2f} ms (A* + shortcut + CubicSpline + velocity profile)")
    print(f"Avg Control Step     : {avg_ctrl_ms:.3f} ms ({1000.0 / max(avg_ctrl_ms, 1e-6):.0f} Hz)")
    print(f"Mean / Max CTE       : {np.mean(cte_arr):.4f} m / {np.max(cte_arr):.4f} m")
    print(f"Min Obstacle Clear   : {np.min(clr_arr):.4f} m")
    print(f"Final Goal Error     : {final_dist:.4f} m")
    print(f"CBF Interventions    : {int(np.sum(cbf_arr))} / {n_steps} steps")
    print(f"Saved Dashboard      : {out_png.resolve()}")
    if gif_path is not None:
        print(f"Saved Animation      : {gif_path.resolve()}")

    return log, out_png


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2D Ground Rover Navigation in a 3DGS Scene")
    parser.add_argument("--ply", type=str, default=None, help="Optional path to a 3DGS .ply file")
    parser.add_argument(
        "--controller",
        type=str,
        default="lqr",
        choices=["lqr", "pure_pursuit"],
        help="Trajectory tracking controller",
    )
    parser.add_argument("--no-cbf", action="store_true", help="Disable CBF-QP safety filter")
    parser.add_argument(
        "--unmapped-obstacle",
        action="store_true",
        help="Place an unmapped Gaussian obstacle on the path to test reactive CBF avoidance",
    )
    parser.add_argument(
        "--init-offset",
        action="store_true",
        help="Start rover with initial lateral and heading error",
    )
    parser.add_argument("--animate", action="store_true", help="Save animated GIF (requires Pillow)")
    parser.add_argument("--show", action="store_true", help="Display interactive Matplotlib window")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_simulation(
        ply_path=args.ply,
        controller_name=args.controller,
        use_cbf=not args.no_cbf,
        add_unmapped_obstacle=args.unmapped_obstacle,
        init_offset=args.init_offset,
        make_gif=args.animate,
        show=args.show,
    )
