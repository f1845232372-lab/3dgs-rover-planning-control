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
    apply_rate_and_grip_limits,
)
from gaussian_scene import (
    GaussianScene,
    ObstacleEllipses2D,
    _add_textured_box,
    create_demo_3dgs_scene,
    create_warehouse_3dgs_scene,
    estimate_navigable_bounds,
    find_navigable_start_goal,
    load_3dgs_ply,
    project_to_2d_obstacles,
    rasterize_occupancy_grid,
)
from planner import plan_astar, shortcut_path, smooth_and_parameterize
from visualizer import SimulationLog, render_dashboard, render_fpv_keyframes, save_animation_gif


def build_unmapped_obstacles_along_path(
    ref_x: np.ndarray,
    ref_y: np.ndarray,
    base_obstacles: ObstacleEllipses2D,
    robot_radius: float,
    count: int = 1,
    seed: int = 7,
    dyn_manager=None,
) -> Tuple[GaussianScene, ObstacleEllipses2D]:
    """Place `count` striped unmapped warning crates along open stretches of the planned route.

    Splits the route into `count` zones and selects passable points with ample static
    clearance (never blocking a narrow doorway) plus small randomized lateral jitter.
    """
    rng = np.random.default_rng(seed)
    n_pts = len(ref_x)
    edges = np.linspace(int(0.14 * n_pts), int(0.86 * n_pts), count + 1, dtype=int)
    palette = [
        (0.95, 0.18, 0.14),  # bright crimson warning crate
        (0.96, 0.45, 0.10),  # vivid hazard orange crate
        (0.86, 0.14, 0.56),  # magenta temporary barrier
    ]

    chosen_xy = []
    m_l, s_l, r_l, o_l, c_l = [], [], [], [], []
    for seg_i in range(count):
        lo, hi = int(edges[seg_i]), int(edges[seg_i + 1])
        candidates = []
        for idx in range(lo, max(lo + 1, hi), 3):
            pt = np.array([ref_x[idx], ref_y[idx]], dtype=np.float64)
            clr, _, _ = base_obstacles.query_clearance_and_grad(pt, robot_radius=robot_radius, search_margin=1.5)
            # Keep spaced from previously placed unmapped obstacles
            if chosen_xy and min(float(np.linalg.norm(pt - c)) for c in chosen_xy) < 2.2:
                continue
            # Keep unmapped static crates clear of moving AGV patrol rails
            if dyn_manager is not None and dyn_manager.count > 0:
                too_close_rail = False
                for sp in dyn_manager.specs:
                    pa = np.asarray(sp.p_start, dtype=np.float64)
                    pb = np.asarray(sp.p_end, dtype=np.float64)
                    ab = pb - pa
                    ab2 = float(np.dot(ab, ab))
                    t_proj = float(np.clip(np.dot(pt - pa, ab) / max(ab2, 1e-8), 0.0, 1.0))
                    if float(np.linalg.norm(pt - (pa + t_proj * ab))) < 0.95:
                        too_close_rail = True
                        break
                if too_close_rail:
                    continue
            candidates.append((clr, idx, pt))

        if not candidates:
            continue
        candidates.sort(key=lambda item: item[0], reverse=True)
        # Pick randomly among top-5 widest corridor spots in this segment for realistic variety
        top_k = candidates[: min(5, len(candidates))]
        pick_clr, pick_idx, pick_pt = top_k[int(rng.integers(0, len(top_k)))]
        if pick_clr < 0.35:
            continue

        # Small random lateral jitter (staying away from walls)
        dx = float(ref_x[min(pick_idx + 2, n_pts - 1)] - ref_x[max(pick_idx - 2, 0)])
        dy = float(ref_y[min(pick_idx + 2, n_pts - 1)] - ref_y[max(pick_idx - 2, 0)])
        norm = max(float(np.hypot(dx, dy)), 1e-6)
        lat = np.array([-dy / norm, dx / norm], dtype=np.float64)
        jitter = float(rng.uniform(-0.10, 0.10))
        cand_pt = pick_pt + jitter * lat
        cand_clr, _, _ = base_obstacles.query_clearance_and_grad(cand_pt, robot_radius=robot_radius, search_margin=1.2)
        final_pt = cand_pt if cand_clr > 0.32 else pick_pt
        chosen_xy.append(final_pt)

        col = palette[seg_i % len(palette)]
        yaw = float(rng.uniform(-0.6, 0.6))
        _add_textured_box(
            rng,
            (float(final_pt[0]), float(final_pt[1]), 0.34),
            (0.32, 0.32, 0.68),
            yaw,
            col,
            0.13,
            m_l,
            s_l,
            r_l,
            o_l,
            c_l,
            include_top=True,
            striped=True,
        )

    if not m_l:
        empty_scene = GaussianScene(
            means=np.empty((0, 3)),
            scales=np.empty((0, 3)),
            rotations=np.empty((0, 4)),
            opacities=np.empty((0,)),
            colors=np.empty((0, 3)),
        )
        return empty_scene, project_to_2d_obstacles(empty_scene)

    extra_scene = GaussianScene(
        means=np.vstack(m_l),
        scales=np.vstack(s_l),
        rotations=np.vstack(r_l),
        opacities=np.concatenate(o_l),
        colors=np.vstack(c_l),
    )
    print(f"[Scenario] Placed {len(chosen_xy)} unmapped obstacle(s) along planned route (seed={seed}).")
    return extra_scene, project_to_2d_obstacles(extra_scene, z_min=0.05, z_max=1.25, min_opacity=0.25)


def merge_scenes(base: GaussianScene, extra: Optional[GaussianScene]) -> GaussianScene:
    """Combine two GaussianScene objects for unified 3DGS rendering."""
    if extra is None or len(extra.means) == 0:
        return base
    return GaussianScene(
        means=np.vstack([base.means, extra.means]),
        scales=np.vstack([base.scales, extra.scales]),
        rotations=np.vstack([base.rotations, extra.rotations]),
        opacities=np.concatenate([base.opacities, extra.opacities]),
        colors=np.vstack([base.colors, extra.colors]),
    )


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
    scene_name: str = "warehouse",
    controller_name: str = "lqr",
    use_cbf: bool = True,
    unmapped_count: int = 0,
    unmapped_seed: int = 7,
    init_offset: bool = False,
    add_disturbance: bool = False,
    odom_drift: bool = False,
    use_splat_loc: bool = False,
    dynamic_obstacles: bool = False,
    use_fpv: bool = True,
    renderer_backend: str = "auto",
    align_ground: bool = False,
    voxel_size: Optional[float] = None,
    scale_factor: float = 1.0,
    auto_scale: bool = False,
    up_hint: Optional[Tuple[float, float, float]] = None,
    start_override: Optional[Tuple[float, float]] = None,
    goal_override: Optional[Tuple[float, float]] = None,
    make_gif: bool = False,
    show: bool = False,
) -> Tuple[SimulationLog, Path]:
    """Run the full 3DGS projection -> A* -> spline -> closed-loop tracking pipeline."""
    rover_cfg = RoverConfig()
    t0 = time.perf_counter()

    # 1. Load or generate 3DGS scene + project 2D obstacles & occupancy grid
    if ply_path:
        z_band = (0.16, 1.25)
        eff_voxel = voxel_size if voxel_size is not None else (None if renderer_backend == "gsplat" else 0.045)
        eff_max_g = None if renderer_backend == "gsplat" else 32000
        scene, align_info = load_3dgs_ply(
            ply_path,
            max_gaussians=eff_max_g,
            min_opacity=0.15,
            voxel_size=eff_voxel,
            auto_align_ground=align_ground,
            scale_factor=scale_factor,
            auto_scale=auto_scale,
            up_hint=up_hint,
            return_align_info=True,
        )
        if align_info is not None:
            print(
                f"[M4-1 Ground Align] {Path(ply_path).name}: {len(scene.means):,} splats | "
                f"tilt={align_info.tilt_deg:.2f} deg | scale={align_info.scale_factor:.2f}x | "
                f"inliers={align_info.inlier_count} ({align_info.inlier_ratio:.1%})."
            )
        bounds = estimate_navigable_bounds(
            scene, z_min=-0.15, z_max=1.35, min_opacity=0.25, margin=0.35, percentile_clip=2.0
        )
        obstacles_2d = project_to_2d_obstacles(
            scene, z_min=0.16, z_max=1.25, min_opacity=0.28, max_scale=0.45, n_sigma=1.7
        )
        auto_start, auto_goal, occ_grid, xs, ys = find_navigable_start_goal(
            scene, obstacles_2d, bounds=bounds, robot_radius=rover_cfg.radius, resolution=0.10
        )
        start = start_override if start_override is not None else auto_start
        goal = goal_override if goal_override is not None else auto_goal
        print(
            f"[M4-1 Real PLY Route] Start={tuple(round(v, 2) for v in start)} -> "
            f"Goal={tuple(round(v, 2) for v in goal)} | Obstacles2D={len(obstacles_2d.centers)}"
        )
    elif scene_name == "warehouse":
        z_band = (0.05, 1.25)
        scene = create_warehouse_3dgs_scene(seed=42)
        bounds = (0.0, 14.0, 0.0, 10.0)
        start = start_override if start_override is not None else (1.2, 1.4)
        goal = goal_override if goal_override is not None else (12.6, 8.6)
        obstacles_2d = project_to_2d_obstacles(scene, z_min=z_band[0], z_max=z_band[1], min_opacity=0.25, n_sigma=2.0)
        occ_grid, xs, ys = rasterize_occupancy_grid(
            obstacles_2d, bounds=bounds, resolution=0.10, robot_radius=rover_cfg.radius
        )
    elif scene_name == "courtyard":
        z_band = (0.05, 1.25)
        scene = create_demo_3dgs_scene(seed=42)
        bounds = (0.0, 12.0, 0.0, 10.0)
        start = start_override if start_override is not None else (1.0, 1.2)
        goal = goal_override if goal_override is not None else (10.8, 8.6)
        obstacles_2d = project_to_2d_obstacles(scene, z_min=z_band[0], z_max=z_band[1], min_opacity=0.25, n_sigma=2.0)
        occ_grid, xs, ys = rasterize_occupancy_grid(
            obstacles_2d, bounds=bounds, resolution=0.10, robot_radius=rover_cfg.radius
        )
    else:
        raise ValueError(f"Unknown scene: {scene_name}")

    # 3. Global path planning + collision-safe shortcutting + time parameterization
    dt = 0.04
    astar_path = plan_astar(start, goal, occ_grid, xs, ys)
    pruned_path = shortcut_path(
        astar_path, obstacles_2d, robot_radius=rover_cfg.radius, safety_margin=0.16, occ_grid=occ_grid, xs=xs, ys=ys
    )
    ref_traj = smooth_and_parameterize(pruned_path, dt=dt, v_max=1.15, a_max=0.95, a_lat_max=0.85)
    plan_ms = (time.perf_counter() - t0) * 1000.0

    dyn_manager = None
    if dynamic_obstacles and not ply_path:
        from dynamic_obstacles import create_courtyard_moving_obstacles, create_warehouse_moving_obstacles

        dyn_manager = (
            create_warehouse_moving_obstacles()
            if scene_name == "warehouse"
            else create_courtyard_moving_obstacles()
        )
        print(f"[V3 Dynamic] Spawned {dyn_manager.count} moving 4D Gaussian obstacles.")

    # Optional unmapped obstacle(s): exist in true physical world & 3DGS camera view,
    # NEVER given to the planner/CBF in advance when FPV vision perception (M2) is active!
    if unmapped_count > 0:
        extra_scene, extra_obs = build_unmapped_obstacles_along_path(
            ref_traj.x,
            ref_traj.y,
            obstacles_2d,
            rover_cfg.radius,
            count=unmapped_count,
            seed=unmapped_seed,
            dyn_manager=dyn_manager,
        )
    else:
        extra_scene, extra_obs = None, None
    true_world_obstacles = merge_obstacles(obstacles_2d, extra_obs)
    render_scene = merge_scenes(scene, extra_scene)
    initial_ref_traj = ref_traj

    if use_splat_loc and not odom_drift:
        odom_drift = True
    if use_splat_loc and not use_fpv:
        raise ValueError("--splat-loc requires FPV 3DGS rendering (cannot combine with --no-fpv).")

    renderer = None
    depth_mapper = None
    localizer = None
    if use_fpv:
        from gsplat_renderer import GSplatRenderer
        from perception import DepthObstacleMapper

        renderer = GSplatRenderer(render_scene, backend=renderer_backend)
        depth_mapper = DepthObstacleMapper(renderer.cfg, obstacles_2d, bounds=bounds)
        # Warmup CUDA kernels once so render timing reflects steady-state loop speed
        renderer.render_numpy(np.array([start[0], start[1], float(ref_traj.theta[0])]))
        if use_splat_loc:
            from localizer import SplatLocConfig, SplatLocLocalizer

            # Splat-Loc renders strictly against the KNOWN static map (never cheats with unmapped crates)
            localizer = SplatLocLocalizer(
                scene,
                renderer.cfg,
                cfg=SplatLocConfig(renderer_backend=renderer_backend),
                device=str(renderer.device),
            )
            warmup_obs = renderer.render_numpy(np.array([start[0], start[1], float(ref_traj.theta[0])]))
            localizer.refine_pose(np.array([start[0], start[1], float(ref_traj.theta[0])]), *warmup_obs)
            localizer.num_updates = 0
            localizer.num_accepted = 0
        # Vision-driven M2: runtime_obstacles starts with ONLY the known static map
        runtime_obstacles = obstacles_2d
    else:
        # Legacy pure-CPU fallback when --no-fpv is explicitly requested
        runtime_obstacles = true_world_obstacles

    # 4. Closed-loop control simulation
    init_theta = float(ref_traj.theta[0])
    init_state = np.array([start[0], start[1], init_theta], dtype=np.float64)
    if init_offset:
        init_state += np.array([0.0, 0.28, -0.35], dtype=np.float64)

    rover = DiffDriveRover(init_state, rover_cfg)
    odom_sim = None
    if odom_drift:
        from localizer import WheelOdometrySimulator

        odom_sim = WheelOdometrySimulator(init_state)

    lqr = LQRTracker(dt=dt)
    pure_pursuit = PurePursuitTracker()
    mppi = None
    if controller_name == "mppi":
        from mppi_controller import GPU_MPPIController

        mppi = GPU_MPPIController(
            rover_cfg,
            runtime_obstacles,
            bounds=bounds,
            device=str(renderer.device) if renderer is not None else None,
        )
        # Warmup CUDA kernels once so reported control latency reflects steady-state loop speed
        mppi.compute_control(init_state, 0.0, 0.0, ref_traj, 0, None, u_prev=(0.0, 0.0))
        mppi.reset()
    cbf = GaussianCBFSafetyFilter(rover_cfg)

    max_steps = len(ref_traj.t) + 320 + 60 * unmapped_count + (120 if dynamic_obstacles else 0)
    dist_rng = np.random.default_rng(123)
    states = []
    est_states_log = []
    raw_odom_log = []
    loc_err_log = []
    raw_odom_err_log = []
    u_nom_list = []
    u_safe_list = []
    ref_v_log = []
    ref_w_log = []
    cte_list = []
    clr_list = []
    dyn_clr_list = []
    cbf_flags = []
    fpv_rgb_list = []
    fpv_depth_list = []
    perceived_snapshots = []
    dyn_snapshots = []
    mppi_pred_snapshots = []

    ctrl_time_total = 0.0
    render_time_total = 0.0
    perc_time_total = 0.0
    loc_time_total = 0.0
    progress_idx = 0
    traj_step_offset = 0
    replan_count = 0
    last_replan_k = -100
    first_detect_t: Optional[float] = None
    cbf_streak = 0
    u_prev = (0.0, 0.0)

    for k in range(max_steps):
        t_cur = k * dt
        states.append(rover.state.copy())
        belief_state = odom_sim.state.copy() if odom_sim is not None else rover.state.copy()

        dyn_obs = None
        if dyn_manager is not None:
            dyn_obs = dyn_manager.states_at(t_cur)
            dyn_snapshots.append(dyn_obs)

        new_perceived = 0
        if renderer is not None:
            if dyn_manager is not None:
                renderer.set_dynamic_gaussians(*dyn_manager.gaussian_splats_at(t_cur))
            t_r0 = time.perf_counter()
            rgb_frame, depth_frame, hit_alpha = renderer.render_numpy(rover.state)
            render_time_total += time.perf_counter() - t_r0
            fpv_rgb_list.append(rgb_frame)
            fpv_depth_list.append(depth_frame)

            # M3 Splat-Loc: differentiable 3DGS pose refinement against live FPV RGB + Depth
            if localizer is not None and odom_sim is not None and k > 0 and (k % localizer.cfg.update_every == 0):
                t_l0 = time.perf_counter()
                refined_pose, accepted, _, _ = localizer.refine_pose(
                    belief_state, rgb_frame, depth_frame, hit_alpha
                )
                loc_time_total += time.perf_counter() - t_l0
                if accepted:
                    odom_sim.set_state(refined_pose)
                    belief_state = odom_sim.state.copy()

            if depth_mapper is not None and ((not ply_path) or (unmapped_count > 0)):
                t_p0 = time.perf_counter()
                ex_circ = (dyn_obs[0], dyn_obs[2]) if dyn_obs is not None else None
                new_perceived = depth_mapper.update(belief_state, depth_frame, hit_alpha, exclude_circles=ex_circ)
                perc_time_total += time.perf_counter() - t_p0
                if new_perceived > 0:
                    perc_obs = depth_mapper.get_perceived_obstacles()
                    runtime_obstacles = merge_obstacles(obstacles_2d, perc_obs)
                    if mppi is not None:
                        mppi.update_esdf(runtime_obstacles)
                    if first_detect_t is None:
                        first_detect_t = t_cur
                        print(
                            f"[M2 Vision] Novel obstacle discovered from FPV depth at t={first_detect_t:.2f}s "
                            f"({len(perc_obs.centers)} voxels)."
                        )
                perceived_snapshots.append(depth_mapper.get_perceived_obstacles().centers.copy())

        if odom_sim is not None:
            est_states_log.append(belief_state.copy())
            raw_odom_log.append(odom_sim.raw_odom_state.copy())
            loc_err_log.append(float(np.hypot(belief_state[0] - rover.state[0], belief_state[1] - rover.state[1])))
            raw_odom_err_log.append(
                float(
                    np.hypot(
                        odom_sim.raw_odom_state[0] - rover.state[0],
                        odom_sim.raw_odom_state[1] - rover.state[1],
                    )
                )
            )

        # Local-window nearest reference point using rover's pose belief (no god's-eye cheat)
        win_lo = max(0, progress_idx - 10)
        win_hi = min(len(ref_traj.t), progress_idx + 40)
        dists_win = np.hypot(ref_traj.x[win_lo:win_hi] - belief_state[0], ref_traj.y[win_lo:win_hi] - belief_state[1])
        nearest_idx = win_lo + int(np.argmin(dists_win))
        progress_idx = max(progress_idx, nearest_idx)

        # Honest ground-truth tracking error relative to reference trajectory
        true_dists_win = np.hypot(ref_traj.x[win_lo:win_hi] - rover.state[0], ref_traj.y[win_lo:win_hi] - rover.state[1])
        cte_list.append(float(np.min(true_dists_win)))

        # Proactive vision-triggered online replanning (uses ONLY camera-perceived obstacles)
        if (
            depth_mapper is not None
            and new_perceived > 0
            and replan_count < 25
            and (k - last_replan_k) >= 16
            and depth_mapper.trajectory_blocked(ref_traj.x, ref_traj.y, nearest_idx, rover_cfg.radius, margin=0.10)
        ):
            perc_obs = depth_mapper.get_perceived_obstacles()
            perc_grid, _, _ = rasterize_occupancy_grid(
                perc_obs, bounds=bounds, resolution=0.10, robot_radius=rover_cfg.radius
            )
            occ_updated = occ_grid | perc_grid
            try:
                re_astar = plan_astar((float(belief_state[0]), float(belief_state[1])), goal, occ_updated, xs, ys)
                re_pruned = shortcut_path(
                    re_astar,
                    runtime_obstacles,
                    robot_radius=rover_cfg.radius,
                    safety_margin=0.16,
                    occ_grid=occ_updated,
                    xs=xs,
                    ys=ys,
                )
                ref_traj = smooth_and_parameterize(
                    re_pruned,
                    dt=dt,
                    v_max=1.15,
                    a_max=0.95,
                    a_lat_max=0.85,
                    v_start=max(0.15, rover.v_act),
                    init_heading=float(belief_state[2]),
                )
                progress_idx = 0
                nearest_idx = 0
                traj_step_offset = k
                replan_count += 1
                last_replan_k = k
                if mppi is not None:
                    mppi.reset()
                print(
                    f"[M2 Replan #{replan_count}] Vision-detected obstacle blocks path at t={k * dt:.2f}s -> replanned detour."
                )
            except (RuntimeError, ValueError) as exc:
                last_replan_k = k
                print(f"[M2 Replan Skipped] t={k * dt:.2f}s ({exc}); relying on CBF-QP.")

        # Time-paced target capped near actual progress so detours never lose the reference carrot
        ref_idx = min(k - traj_step_offset, len(ref_traj.t) - 1)
        target_idx = min(max(ref_idx, nearest_idx), min(nearest_idx + 12, len(ref_traj.t) - 1))
        rv = float(ref_traj.v[target_idx])
        rw = float(ref_traj.omega[target_idx])
        dist_goal_belief = float(np.hypot(belief_state[0] - goal[0], belief_state[1] - goal[1]))
        if target_idx == len(ref_traj.t) - 1 and dist_goal_belief > 0.10:
            rv = max(rv, 0.30)
        ref_v_log.append(rv)
        ref_w_log.append(rw)

        t_ctrl_start = time.perf_counter()
        if controller_name == "lqr":
            u_nom = lqr.compute_control(
                belief_state,
                float(ref_traj.x[target_idx]),
                float(ref_traj.y[target_idx]),
                float(ref_traj.theta[target_idx]),
                rv,
                rw,
            )
        elif controller_name == "pure_pursuit":
            u_nom = pure_pursuit.compute_control(belief_state, ref_traj, nearest_idx)
        elif controller_name == "mppi" and mppi is not None:
            u_nom = mppi.compute_control(
                belief_state,
                rover.v_act,
                rover.omega_act,
                ref_traj,
                target_idx,
                dyn_obs=dyn_obs,
                u_prev=u_prev,
            )
            mppi_pred_snapshots.append(mppi.last_pred_xy.copy() if mppi.last_pred_xy is not None else None)
        else:
            raise ValueError(f"Unknown controller: {controller_name}")

        if use_cbf:
            v_s, w_s, intervened, min_clr_known = cbf.filter(
                belief_state, u_nom, runtime_obstacles, u_prev=u_prev, dyn_obs=dyn_obs
            )
        else:
            min_clr_known, _, _ = runtime_obstacles.query_clearance_and_grad(
                belief_state[:2], robot_radius=rover_cfg.radius
            )
            v_s, w_s, intervened = u_nom[0], u_nom[1], False

        v_s, w_s = apply_rate_and_grip_limits(
            (v_s, w_s),
            u_prev,
            dt,
            rover_cfg,
            emergency=(intervened and min_clr_known < 0.08),
        )
        ctrl_time_total += time.perf_counter() - t_ctrl_start
        u_prev = (v_s, w_s)

        # Honest ground-truth clearance evaluation against ALL real static + dynamic obstacles
        true_clr, _, _ = true_world_obstacles.query_clearance_and_grad(
            rover.state[:2], robot_radius=rover_cfg.radius, search_margin=0.8
        )
        if dyn_obs is not None and len(dyn_obs[0]) > 0:
            d_centers, _, d_radii = dyn_obs
            d_dists = np.hypot(d_centers[:, 0] - rover.state[0], d_centers[:, 1] - rover.state[1])
            min_d_clr = float(np.min(d_dists - (rover_cfg.radius + d_radii)))
            dyn_clr_list.append(min_d_clr)
            true_clr = min(true_clr, min_d_clr)

        u_nom_list.append(u_nom)
        u_safe_list.append((v_s, w_s))
        clr_list.append(true_clr)
        cbf_flags.append(intervened)

        if add_disturbance:
            t_now = k * dt
            dist_v = 0.06 * np.sin(1.6 * t_now) + float(dist_rng.normal(0.0, 0.03))
            dist_w = 0.18 * np.sin(2.1 * t_now) + float(dist_rng.normal(0.0, 0.06))
        else:
            dist_v, dist_w = 0.0, 0.0

        rover.step(v_s, w_s, dt, dist_v=dist_v, dist_omega=dist_w)
        if odom_sim is not None:
            odom_sim.propagate(rover.v_act, rover.omega_act, dt)

        # Reactive fallback replanning if CBF sustains intervention (both M2 and --no-fpv fallback)
        cbf_streak = (cbf_streak + 1) if intervened else 0
        if use_cbf and replan_count < 25 and (k - last_replan_k) >= 16 and cbf_streak >= 8:
            perc_fallback_obs = depth_mapper.get_perceived_obstacles() if depth_mapper is not None else extra_obs
            if perc_fallback_obs is not None and len(perc_fallback_obs.centers) > 0:
                extra_grid, _, _ = rasterize_occupancy_grid(
                    perc_fallback_obs, bounds=bounds, resolution=0.10, robot_radius=rover_cfg.radius
                )
                occ_updated = occ_grid | extra_grid
                try:
                    re_astar = plan_astar((float(belief_state[0]), float(belief_state[1])), goal, occ_updated, xs, ys)
                    re_pruned = shortcut_path(
                        re_astar,
                        runtime_obstacles,
                        robot_radius=rover_cfg.radius,
                        safety_margin=0.16,
                        occ_grid=occ_updated,
                        xs=xs,
                        ys=ys,
                    )
                    ref_traj = smooth_and_parameterize(
                        re_pruned,
                        dt=dt,
                        v_max=1.15,
                        a_max=0.95,
                        a_lat_max=0.85,
                        v_start=max(0.15, rover.v_act),
                        init_heading=float(belief_state[2]),
                    )
                    progress_idx = 0
                    traj_step_offset = k + 1
                    replan_count += 1
                    last_replan_k = k
                    if mppi is not None:
                        mppi.reset()
                    print(f"[Online Replan #{replan_count}] CBF-triggered detour at t={k * dt:.2f}s.")
                except (RuntimeError, ValueError) as exc:
                    last_replan_k = k
                    print(f"[Online Replan Skipped] t={k * dt:.2f}s ({exc}); relying on CBF-QP.")

        if target_idx == len(ref_traj.t) - 1 and dist_goal_belief < 0.06 and abs(rover.v_act) < 0.08:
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
        est_states=np.asarray(est_states_log, dtype=np.float64) if est_states_log else None,
        raw_odom_states=np.asarray(raw_odom_log, dtype=np.float64) if raw_odom_log else None,
        loc_pos_err=np.asarray(loc_err_log, dtype=np.float64) if loc_err_log else None,
        raw_odom_err=np.asarray(raw_odom_err_log, dtype=np.float64) if raw_odom_err_log else None,
    )

    final_perceived = depth_mapper.get_perceived_obstacles() if depth_mapper is not None else None
    out_png = render_dashboard(
        scene=scene,
        obstacles=obstacles_2d,
        extra_obstacles=extra_obs,
        astar_path=astar_path,
        ref_traj=initial_ref_traj,
        replanned_traj=ref_traj if replan_count > 0 else None,
        perceived_obstacles=final_perceived,
        dyn_manager=dyn_manager,
        log=log,
        rover_radius=rover_cfg.radius,
        bounds=bounds,
        z_band=z_band,
        save_path=Path("outputs") / "simulation_summary.png",
        show=show,
    )

    fpv_rgb_arr = np.asarray(fpv_rgb_list, dtype=np.float32) if fpv_rgb_list else None
    fpv_depth_arr = np.asarray(fpv_depth_list, dtype=np.float32) if fpv_depth_list else None

    fpv_png = None
    if fpv_rgb_arr is not None and fpv_depth_arr is not None:
        fpv_png = render_fpv_keyframes(
            fpv_rgb=fpv_rgb_arr,
            fpv_depth=fpv_depth_arr,
            log=log,
            save_path=Path("outputs") / "fpv_keyframes.png",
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
            fpv_rgb=fpv_rgb_arr,
            fpv_depth=fpv_depth_arr,
            perceived_snapshots=perceived_snapshots if depth_mapper is not None else None,
            dyn_snapshots=dyn_snapshots if dyn_manager is not None else None,
            dyn_colors=[sp.color for sp in dyn_manager.specs] if dyn_manager is not None else None,
            mppi_pred_snapshots=mppi_pred_snapshots if mppi is not None else None,
            fov_deg=renderer.cfg.fov_x_deg if renderer is not None else 78.0,
            sense_range=depth_mapper.cfg.max_range if depth_mapper is not None else 2.65,
        )

    final_dist = float(np.hypot(states_arr[-1, 0] - goal[0], states_arr[-1, 1] - goal[1]))
    avg_ctrl_ms = (ctrl_time_total / n_steps) * 1000.0
    path_len = float(np.sum(np.hypot(np.diff(states_arr[:, 0]), np.diff(states_arr[:, 1]))))
    max_alat = float(np.max(np.abs(u_safe_arr[:, 0] * u_safe_arr[:, 1])))
    print("=== 3DGS 2D Rover Planning & Control Summary ===")
    print(f"Scene / Gaussians    : {scene_name if not ply_path else Path(ply_path).name} ({len(scene.means)} -> {len(obstacles_2d.centers)} 2D obs)")
    mode_tag = (
        f"{controller_name.upper()} | CBF-QP={'ON' if use_cbf else 'OFF'} | "
        f"Disturbance={'ON' if add_disturbance else 'OFF'} | DynObs={dyn_manager.count if dyn_manager else 0}"
    )
    print(f"Controller / Modes   : {mode_tag}")
    print(f"Planning Time        : {plan_ms:.2f} ms (Path length: {path_len:.2f} m)")
    print(f"Avg Control Step     : {avg_ctrl_ms:.3f} ms ({1000.0 / max(avg_ctrl_ms, 1e-6):.0f} Hz)")
    if renderer is not None:
        avg_ren_ms = (render_time_total / n_steps) * 1000.0
        avg_perc_ms = (perc_time_total / n_steps) * 1000.0
        n_perc = len(final_perceived.centers) if final_perceived is not None else 0
        print(
            f"Avg FPV Render Step  : {avg_ren_ms:.3f} ms ({1000.0 / max(avg_ren_ms, 1e-6):.0f} FPS on {renderer.device})"
        )
        print(
            f"M2 Depth Perception  : {avg_perc_ms:.3f} ms/step | Perceived Voxels: {n_perc} | Replans: {replan_count}"
        )
    if odom_sim is not None and log.loc_pos_err is not None and log.raw_odom_err is not None:
        if localizer is not None:
            avg_loc_ms = (loc_time_total / max(localizer.num_updates, 1)) * 1000.0
            print(
                f"M3 Splat-Loc         : ON ({localizer.num_accepted}/{localizer.num_updates} accepted, "
                f"{avg_loc_ms:.1f} ms/upd) | Mean/Max ATE: {np.mean(log.loc_pos_err):.4f} / {np.max(log.loc_pos_err):.4f} m "
                f"(Raw Odom Max: {np.max(log.raw_odom_err):.2f} m)"
            )
        else:
            print(
                f"M3 Splat-Loc         : OFF (Pure Odom Drift) | Mean/Max ATE: "
                f"{np.mean(log.loc_pos_err):.4f} / {np.max(log.loc_pos_err):.4f} m"
            )
    col_steps = int(np.sum(clr_arr < 0.0))
    print(f"Mean / Max CTE       : {np.mean(cte_arr):.4f} m / {np.max(cte_arr):.4f} m")
    dyn_clr_str = f" | Min Dyn Clear: {min(dyn_clr_list):.4f} m" if dyn_clr_list else ""
    print(
        f"Min Obstacle Clear   : {np.min(clr_arr):.4f} m{dyn_clr_str} (Collisions: {col_steps} steps) | Max |a_lat|: {max_alat:.2f} m/s^2"
    )
    print(f"Final Goal Error     : {final_dist:.4f} m")
    print(f"CBF Interventions    : {int(np.sum(cbf_arr))} / {n_steps} steps")
    print(f"Saved Dashboard      : {out_png.resolve()}")
    if fpv_png is not None:
        print(f"Saved FPV Keyframes  : {fpv_png.resolve()}")
    if gif_path is not None:
        print(f"Saved Animation      : {gif_path.resolve()}")

    return log, out_png


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2D Ground Rover Navigation in a 3DGS Scene")
    parser.add_argument("--ply", type=str, default=None, help="Optional path to a 3DGS .ply file")
    parser.add_argument(
        "--scene",
        type=str,
        default="warehouse",
        choices=["warehouse", "courtyard"],
        help="Built-in synthetic 3DGS test scene",
    )
    parser.add_argument(
        "--controller",
        type=str,
        default="lqr",
        choices=["lqr", "pure_pursuit", "mppi"],
        help="Trajectory tracking controller (lqr, pure_pursuit, or GPU-parallel mppi)",
    )
    parser.add_argument("--no-cbf", action="store_true", help="Disable CBF-QP safety filter")
    parser.add_argument(
        "--unmapped-obstacle",
        action="store_true",
        help="Place 1 unmapped Gaussian obstacle on the path (shorthand for --unmapped-count 1)",
    )
    parser.add_argument(
        "--unmapped-count",
        type=int,
        default=0,
        help="Number of random unmapped obstacles to place along the planned route (e.g. 3)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Random seed for unmapped obstacle placement",
    )
    parser.add_argument(
        "--init-offset",
        action="store_true",
        help="Start rover with initial lateral and heading error",
    )
    parser.add_argument(
        "--disturbance",
        action="store_true",
        help="Inject continuous wheel-slip and yaw-rate disturbances into rover dynamics",
    )
    parser.add_argument(
        "--odom-drift",
        action="store_true",
        help="Simulate realistic wheel-odometry drift (controller/perception use drifted pose belief)",
    )
    parser.add_argument(
        "--splat-loc",
        action="store_true",
        help="Enable M3 differentiable 3DGS pose refinement (Splat-Loc) to cancel odometry drift",
    )
    parser.add_argument(
        "--dynamic-obstacles",
        action="store_true",
        help="Spawn V3 4D moving warehouse obstacles patrolling across the rover corridors",
    )
    parser.add_argument("--no-fpv", action="store_true", help="Disable PyTorch 3DGS first-person rendering")
    parser.add_argument(
        "--renderer",
        type=str,
        default="auto",
        choices=["auto", "gsplat", "torch"],
        help="3DGS renderer backend (auto prefers gsplat on Linux CUDA, falls back to PyTorch)",
    )
    parser.add_argument(
        "--align-ground",
        action="store_true",
        help="Automatically level loaded .ply scene onto Z=0 via RANSAC floor detection",
    )
    parser.add_argument(
        "--voxel-size",
        type=float,
        default=None,
        help="Optional 3D voxel downsampling size in meters for large .ply scenes (e.g. 0.05)",
    )
    parser.add_argument("--scale-factor", type=float, default=1.0, help="Optional metric scale multiplier for --ply")
    parser.add_argument("--auto-scale", action="store_true", help="Auto-calibrate uncalibrated COLMAP --ply room scale")
    parser.add_argument("--up-hint", type=float, nargs=3, default=None, metavar=("UX", "UY", "UZ"))
    parser.add_argument("--start", type=float, nargs=2, default=None, metavar=("X", "Y"))
    parser.add_argument("--goal", type=float, nargs=2, default=None, metavar=("X", "Y"))
    parser.add_argument("--animate", action="store_true", help="Save animated GIF (requires Pillow)")
    parser.add_argument("--show", action="store_true", help="Display interactive Matplotlib window")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    n_unmapped = args.unmapped_count if args.unmapped_count > 0 else (1 if args.unmapped_obstacle else 0)
    run_simulation(
        ply_path=args.ply,
        scene_name=args.scene,
        controller_name=args.controller,
        use_cbf=not args.no_cbf,
        unmapped_count=n_unmapped,
        unmapped_seed=args.seed,
        init_offset=args.init_offset,
        add_disturbance=args.disturbance,
        odom_drift=args.odom_drift,
        use_splat_loc=args.splat_loc,
        dynamic_obstacles=args.dynamic_obstacles,
        use_fpv=not args.no_fpv,
        renderer_backend=args.renderer,
        align_ground=args.align_ground,
        voxel_size=args.voxel_size,
        scale_factor=args.scale_factor,
        auto_scale=args.auto_scale,
        up_hint=tuple(args.up_hint) if args.up_hint is not None else None,
        start_override=tuple(args.start) if args.start is not None else None,
        goal_override=tuple(args.goal) if args.goal is not None else None,
        make_gif=args.animate,
        show=args.show,
    )
