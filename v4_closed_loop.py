"""M4-2 / Industrial V4: Fast-Slow Dual-System Closed-Loop Runner, Watchdog & Monte-Carlo Bench.

Architecture:
- Slow System (0.5~1.5 Hz): `AsyncSlowPlanner` wrapping `VLAPlanner` (Mock local / Remote RTX 4090
  Qwen2.5-VL-7B / Local HF+LoRA) with `"sync"`, `"sim_delayed"`, and non-blocking `"threaded"`
  execution, delayed-action re-anchoring, and a 3-state Fail-Safe Watchdog.
- Fast System (25~90 Hz): Reuses V3 `GPU_MPPIController` + velocity-aware `GaussianCBFSafetyFilter`
  + M2 `DepthObstacleMapper` + M3 `SplatLocLocalizer` so the rover stays 0-collision even under
  slow-system inference latency, hallucinated waypoints, or mid-mission VLM outages.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from async_vla_runtime import (
    AsyncRuntimeConfig,
    AsyncSlowPlanner,
    SensorFrame,
    WatchdogConfig,
    WatchdogStatus,
    build_watchdog_override_trajectory,
)
from controller import (
    DiffDriveRover,
    GaussianCBFSafetyFilter,
    LQRTracker,
    RoverConfig,
    apply_rate_and_grip_limits,
)
from gaussian_scene import (
    ObstacleEllipses2D,
    create_demo_3dgs_scene,
    create_warehouse_3dgs_scene,
    estimate_navigable_bounds,
    find_navigable_start_goal,
    load_3dgs_ply,
    project_to_2d_obstacles,
)
from gsplat_renderer import GSplatRenderer
from main import build_unmapped_obstacles_along_path, merge_obstacles, merge_scenes
from mppi_controller import GPU_MPPIController, MPPIConfig
from perception import DepthObstacleMapper
from vla_planner import (
    SemanticLandmark,
    VLAAction,
    VLAConfig,
    VLAPlanner,
    default_instruction_for_scene,
    vla_action_to_local_trajectory,
)
from visualizer import _draw_2d_gaussians


@dataclass
class V4EpisodeResult:
    """Complete telemetry and metrics for one V4 Fast-Slow closed-loop navigation episode."""

    label: str
    scene_name: str
    instruction: str
    backend: str
    renderer_backend: str
    async_mode: str
    sim_latency_s: float
    use_cbf: bool
    success: bool
    reason_stop: str
    t: np.ndarray
    states: np.ndarray
    u_safe: np.ndarray
    clearance: np.ndarray
    dyn_clearance: Optional[np.ndarray]
    dist_to_goal: np.ndarray
    cbf_intervened: np.ndarray
    watchdog_states: List[str]
    watchdog_degraded_steps: int
    watchdog_estop_steps: int
    slow_times: np.ndarray
    slow_actions: List[VLAAction]
    slow_poses: List[np.ndarray]
    keyframe_rgb: List[Tuple[float, np.ndarray, str]]
    loc_pos_err: Optional[np.ndarray]
    path_length_m: float
    final_goal_err_m: float
    min_clearance_m: float
    collision_steps: int
    cbf_interventions: int
    avg_fast_ctrl_ms: float
    avg_render_ms: float
    avg_slow_vla_ms: float
    vla_parse_rate: float
    reanchored_count: int
    dropped_outage_count: int
    perceived_voxels: int
    bounds: Tuple[float, float, float, float]
    start: Tuple[float, float]
    goal: Tuple[float, float]
    obstacles_2d: ObstacleEllipses2D = field(repr=False, default=None)
    extra_obstacles: Optional[ObstacleEllipses2D] = field(repr=False, default=None)
    perceived_obstacles: Optional[ObstacleEllipses2D] = field(repr=False, default=None)
    dyn_manager: object = field(repr=False, default=None)


def run_v4_episode(
    ply_path: Optional[str] = None,
    scene_name: str = "warehouse",
    instruction: Optional[str] = None,
    vla_cfg: Optional[VLAConfig] = None,
    async_cfg: Optional[AsyncRuntimeConfig] = None,
    controller_name: str = "mppi",
    use_cbf: bool = True,
    dynamic_obstacles: bool = False,
    dyn_phase_offset: float = 0.0,
    unmapped_count: int = 0,
    unmapped_seed: int = 7,
    init_jitter: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    odom_drift: bool = False,
    use_splat_loc: bool = False,
    renderer_backend: str = "auto",
    align_ground: bool = False,
    voxel_size: Optional[float] = None,
    scale_factor: float = 1.0,
    auto_scale: bool = False,
    up_hint: Optional[Tuple[float, float, float]] = None,
    start_override: Optional[Tuple[float, float]] = None,
    goal_override: Optional[Tuple[float, float]] = None,
    max_time_s: float = 64.0,
    label: str = "V4-FastSlow",
    verbose: bool = True,
    shared_vla: Optional[VLAPlanner] = None,
    save_dashboard: Optional[Path] = None,
    save_trace_json: Optional[Path] = None,
) -> V4EpisodeResult:
    """Execute one full V4 Fast-Slow (Async VLA + Watchdog + MPPI/CBF-QP) navigation run."""
    vcfg = vla_cfg if vla_cfg is not None else VLAConfig()
    acfg = (
        async_cfg
        if async_cfg is not None
        else AsyncRuntimeConfig(mode="sync", slow_period_s=vcfg.slow_period_s)
    )
    dt = 0.04
    rover_cfg = RoverConfig()
    custom_landmarks: Optional[List[SemanticLandmark]] = None
    auto_init_yaw: Optional[float] = None

    # 1. Load or build 3DGS scene
    if ply_path:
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
        if align_info is not None and verbose:
            print(
                f"[M4-1 Real PLY] {Path(ply_path).name}: {len(scene.means):,} splats | "
                f"tilt={align_info.tilt_deg:.2f} deg | scale={align_info.scale_factor:.2f}x | "
                f"floor_inliers={align_info.inlier_count} ({align_info.inlier_ratio:.1%})"
            )
        bounds = estimate_navigable_bounds(
            scene, z_min=-0.15, z_max=1.35, min_opacity=0.25, margin=0.35, percentile_clip=2.0
        )
        # Real COLMAP floors have ~5-12 cm roughness; z_min=0.16 avoids false floor obstacles
        obstacles_2d = project_to_2d_obstacles(
            scene, z_min=0.16, z_max=1.25, min_opacity=0.28, max_scale=0.45, n_sigma=1.7
        )
        auto_start, auto_goal, occ_nav, xs_nav, ys_nav = find_navigable_start_goal(
            scene, obstacles_2d, bounds=bounds, robot_radius=rover_cfg.radius, resolution=0.10
        )
        start = start_override if start_override is not None else auto_start
        goal = goal_override if goal_override is not None else auto_goal
        scene_id = Path(ply_path).stem

        # Build coarse topological room checkpoints (every ~2.4 m) for Route A VLA without leaking dense A*
        try:
            from planner import plan_astar

            topo_path = plan_astar(start, goal, occ_nav, xs_nav, ys_nav)
            if len(topo_path) >= 2:
                tan_i = min(6, len(topo_path) - 1)
                auto_init_yaw = float(
                    np.arctan2(topo_path[tan_i, 1] - start[1], topo_path[tan_i, 0] - start[0])
                )
                diffs = np.linalg.norm(np.diff(topo_path, axis=0), axis=1)
                s_cum = np.concatenate([[0.0], np.cumsum(diffs)])
                total_s = float(s_cum[-1])
                lms: List[SemanticLandmark] = []
                s_pos = 2.4
                idx_cp = 1
                while s_pos < total_s - 0.8:
                    px = float(np.interp(s_pos, s_cum, topo_path[:, 0]))
                    py = float(np.interp(s_pos, s_cum, topo_path[:, 1]))
                    lms.append(
                        SemanticLandmark(
                            name=f"room_cp_{idx_cp}",
                            xy=(px, py),
                            keywords=(f"cp {idx_cp}", "room", "corridor"),
                            capture_radius=0.80,
                            description=f"Indoor room waypoint #{idx_cp} along walkable floor",
                        )
                    )
                    s_pos += 2.4
                    idx_cp += 1
                lms.append(
                    SemanticLandmark(
                        name="room_goal",
                        xy=goal,
                        keywords=("goal", "target", "终点"),
                        capture_radius=0.55,
                        description="Final destination inside the real 3DGS room",
                    )
                )
                custom_landmarks = lms
                if verbose:
                    print(
                        f"[M4-1 Real PLY Route] Start={tuple(round(v, 2) for v in start)} -> "
                        f"Goal={tuple(round(v, 2) for v in goal)} | Geodesic={total_s:.2f}m | "
                        f"Checkpoints={len(lms)} | Obstacles2D={len(obstacles_2d.centers)}"
                    )
        except Exception as exc:
            if verbose:
                print(f"[M4-1 Real PLY] Coarse checkpoint extraction skipped ({exc}); using direct goal.")
    elif scene_name == "warehouse":
        scene = create_warehouse_3dgs_scene(seed=42)
        bounds = (0.0, 14.0, 0.0, 10.0)
        start = start_override if start_override is not None else (1.2, 1.4)
        goal = goal_override if goal_override is not None else (12.6, 8.6)
        scene_id = "warehouse"
        obstacles_2d = project_to_2d_obstacles(scene, z_min=0.05, z_max=1.25, min_opacity=0.25, n_sigma=2.0)
    elif scene_name == "courtyard":
        scene = create_demo_3dgs_scene(seed=42)
        bounds = (0.0, 12.0, 0.0, 10.0)
        start = start_override if start_override is not None else (1.0, 1.2)
        goal = goal_override if goal_override is not None else (10.8, 8.6)
        scene_id = "courtyard"
        obstacles_2d = project_to_2d_obstacles(scene, z_min=0.05, z_max=1.25, min_opacity=0.25, n_sigma=2.0)
    else:
        raise ValueError(f"Unknown scene: {scene_name}")

    task_text = instruction if instruction else default_instruction_for_scene(scene_id)

    # 2. Optional V3 4D moving obstacles & M2 unmapped static crates
    dyn_manager = None
    if dynamic_obstacles and not ply_path:
        from dynamic_obstacles import create_courtyard_moving_obstacles, create_warehouse_moving_obstacles

        dyn_manager = (
            create_warehouse_moving_obstacles()
            if scene_id == "warehouse"
            else create_courtyard_moving_obstacles()
        )

    extra_scene, extra_obs = None, None
    if unmapped_count > 0:
        from gaussian_scene import rasterize_occupancy_grid
        from planner import plan_astar

        occ_tmp, xs_tmp, ys_tmp = rasterize_occupancy_grid(
            obstacles_2d, bounds=bounds, resolution=0.10, robot_radius=rover_cfg.radius
        )
        ref_pts = plan_astar(start, goal, occ_tmp, xs_tmp, ys_tmp)
        extra_scene, extra_obs = build_unmapped_obstacles_along_path(
            ref_pts[:, 0],
            ref_pts[:, 1],
            obstacles_2d,
            rover_cfg.radius,
            count=unmapped_count,
            seed=unmapped_seed,
            dyn_manager=dyn_manager,
        )

    true_world_obstacles = merge_obstacles(obstacles_2d, extra_obs)
    render_scene = merge_scenes(scene, extra_scene)
    runtime_obstacles = obstacles_2d

    # 3. Initialize M4-1 Renderer, M2 Perception, M3 Localizer, V3 Fast Stack & Async Slow VLA
    renderer = GSplatRenderer(render_scene, backend=renderer_backend)
    depth_mapper = DepthObstacleMapper(renderer.cfg, obstacles_2d, bounds=bounds)

    base_yaw = auto_init_yaw if auto_init_yaw is not None else (1.15 if scene_id == "warehouse" else 0.70)
    init_state = np.array(
        [
            start[0] + float(init_jitter[0]),
            start[1] + float(init_jitter[1]),
            base_yaw + float(init_jitter[2]),
        ],
        dtype=np.float64,
    )
    renderer.render_numpy(init_state)  # CUDA warmup

    if use_splat_loc and not odom_drift:
        odom_drift = True
    odom_sim = None
    localizer = None
    if odom_drift:
        from localizer import SplatLocConfig, SplatLocLocalizer, WheelOdometrySimulator

        odom_sim = WheelOdometrySimulator(init_state)
        if use_splat_loc:
            localizer = SplatLocLocalizer(
                scene,
                renderer.cfg,
                cfg=SplatLocConfig(renderer_backend=renderer_backend),
                device=str(renderer.device),
            )
            w_obs = renderer.render_numpy(init_state)
            localizer.refine_pose(init_state, *w_obs)
            localizer.num_updates = 0
            localizer.num_accepted = 0

    rover = DiffDriveRover(init_state, rover_cfg)
    if shared_vla is not None:
        vla = shared_vla
        vla.scene_name = scene_id
        vla.goal_xy = goal
        vla.num_calls = 0
        vla.num_parse_ok = 0
        vla.total_latency_ms = 0.0
        if custom_landmarks is not None:
            vla._init_landmarks(custom_landmarks)
    else:
        vla = VLAPlanner(cfg=vcfg, scene_name=scene_id, goal_xy=goal, custom_landmarks=custom_landmarks)
    if custom_landmarks is None:
        vla.reset_mission(task_text)
    else:
        vla._subgoal_idx = 0
        vla._last_steer_sign = 0.0
        vla.clear_history()
    async_planner = AsyncSlowPlanner(vla, cfg=acfg)

    mppi = None
    lqr = LQRTracker(dt=dt)
    if controller_name == "mppi":
        mppi_cfg = MPPIConfig(
            w_pos=11.0,
            w_terminal=3.5,
            static_soft_margin=0.20,
            static_hard_margin=0.06,
        )
        mppi = GPU_MPPIController(
            rover_cfg,
            runtime_obstacles,
            bounds=bounds,
            cfg=mppi_cfg,
            device=str(renderer.device),
        )
    cbf = GaussianCBFSafetyFilter(rover_cfg)

    max_steps = int(round(max_time_s / dt))

    states_log = []
    u_safe_log = []
    clr_log = []
    dyn_clr_log = []
    dist_goal_log = []
    cbf_flags = []
    watchdog_log: List[str] = []
    loc_err_log = []
    slow_times = []
    slow_actions: List[VLAAction] = []
    slow_poses: List[np.ndarray] = []
    keyframe_rgb: List[Tuple[float, np.ndarray, str]] = []

    local_traj = None
    local_traj_start_k = 0
    u_prev = (0.0, 0.0)
    ctrl_time_total = 0.0
    render_time_total = 0.0
    reason_stop = "timeout"
    success = False

    # Warmup MPPI once before timing
    if mppi is not None:
        dummy_act = VLAAction(
            waypoints_ego=np.array([[0.5, 0.0], [1.0, 0.0], [1.5, 0.0]]),
            waypoints_world=np.array(
                [
                    [init_state[0] + 0.5, init_state[1]],
                    [init_state[0] + 1.0, init_state[1]],
                    [init_state[0] + 1.5, init_state[1]],
                ]
            ),
            semantic_action="MOVE_FORWARD",
            target_speed=0.6,
        )
        dummy_traj = vla_action_to_local_trajectory(init_state, 0.0, dummy_act, dt=dt)
        mppi.compute_control(init_state, 0.0, 0.0, dummy_traj, 0, None, u_prev=(0.0, 0.0))
        mppi.reset()

    # Ensure local HuggingFace VLM weights finish downloading/loading before real-time loop starts
    vla.warmup()

    try:
        for k in range(max_steps):
            t_step_wall0 = time.perf_counter()
            t_cur = k * dt
            t_dyn = t_cur + dyn_phase_offset
            states_log.append(rover.state.copy())
            belief_state = odom_sim.state.copy() if odom_sim is not None else rover.state.copy()

            dyn_obs = None
            if dyn_manager is not None:
                dyn_obs = dyn_manager.states_at(t_dyn)
                renderer.set_dynamic_gaussians(*dyn_manager.gaussian_splats_at(t_dyn))

            # Fast-system FPV rendering (for M2 depth perception + M3 Splat-Loc)
            t_r0 = time.perf_counter()
            rgb_frame, depth_frame, hit_alpha = renderer.render_numpy(rover.state)
            render_time_total += time.perf_counter() - t_r0

            # M3 Splat-Loc pose refinement
            if localizer is not None and odom_sim is not None and k > 0 and (k % localizer.cfg.update_every == 0):
                refined_pose, accepted, _, _ = localizer.refine_pose(
                    belief_state, rgb_frame, depth_frame, hit_alpha
                )
                if accepted:
                    odom_sim.set_state(refined_pose)
                    belief_state = odom_sim.state.copy()

            if odom_sim is not None:
                loc_err_log.append(float(np.hypot(belief_state[0] - rover.state[0], belief_state[1] - rover.state[1])))

            # M2 online depth perception (discovers unmapped static crates; skip on real PLY when unmapped=0)
            if (not ply_path) or (unmapped_count > 0):
                ex_circ = (dyn_obs[0], dyn_obs[2]) if dyn_obs is not None else None
                new_perc = depth_mapper.update(belief_state, depth_frame, hit_alpha, exclude_circles=ex_circ)
                if new_perc > 0:
                    perc_obs = depth_mapper.get_perceived_obstacles()
                    runtime_obstacles = merge_obstacles(obstacles_2d, perc_obs)
                    if mppi is not None:
                        mppi.update_esdf(runtime_obstacles)

            # ---- SLOW SYSTEM (Async / Delayed / Sync): SensorFrame -> AsyncSlowPlanner ----
            if vcfg.backend == "mock":
                vlm_rgb = np.clip(rgb_frame * 255.0, 0.0, 255.0).astype(np.uint8)
            elif async_planner.needs_vlm_frame(t_cur):
                vlm_rgb = renderer.render_vlm_rgb(
                    rover.state, width=vcfg.vlm_image_width, height=vcfg.vlm_image_height
                )
            else:
                vlm_rgb = np.zeros((1, 1, 3), dtype=np.uint8)

            frame = SensorFrame(
                timestamp_s=t_cur,
                pose_belief=belief_state,
                v_act=rover.v_act,
                omega_act=rover.omega_act,
                rgb_uint8=vlm_rgb,
                depth_frame=depth_frame,
                hit_alpha=hit_alpha,
            )
            new_act, wd_status, is_new_plan = async_planner.step(frame, task_text)
            watchdog_log.append(wd_status)

            if is_new_plan and new_act is not None:
                slow_times.append(t_cur)
                slow_actions.append(new_act)
                slow_poses.append(belief_state.copy())

                if len(keyframe_rgb) < 120:
                    tag = f"t={t_cur:.1f}s | {new_act.semantic_action} | {new_act.subgoal_name}"
                    keyframe_rgb.append((t_cur, np.clip(rgb_frame, 0.0, 1.0), tag))

                local_traj = vla_action_to_local_trajectory(belief_state, rover.v_act, new_act, dt=dt)
                local_traj_start_k = k

            # Apply Watchdog override safely (also holds cleanly until very first async plan arrives)
            if local_traj is None or wd_status != WatchdogStatus.HEALTHY:
                eff_status = WatchdogStatus.FAILED_SAFE_STOP if local_traj is None else wd_status
                active_traj = build_watchdog_override_trajectory(
                    belief_state,
                    rover.v_act,
                    eff_status,
                    local_traj,
                    dt=dt,
                    degraded_speed_cap=acfg.watchdog.degraded_speed_cap,
                )
            else:
                active_traj = local_traj

            assert active_traj is not None
            if local_traj is None or wd_status == WatchdogStatus.FAILED_SAFE_STOP:
                target_idx = 0
            else:
                local_k = min(k - local_traj_start_k, len(active_traj.t) - 1)
                dists_loc = np.hypot(active_traj.x - belief_state[0], active_traj.y - belief_state[1])
                near_loc = int(np.argmin(dists_loc))
                target_idx = min(max(local_k, near_loc), len(active_traj.t) - 1)

            # ---- FAST SYSTEM (25~90 Hz): MPPI / LQR + Velocity-Aware CBF-QP ----
            t_c0 = time.perf_counter()
            if controller_name == "mppi" and mppi is not None:
                u_nom = mppi.compute_control(
                    belief_state,
                    rover.v_act,
                    rover.omega_act,
                    active_traj,
                    target_idx,
                    dyn_obs=dyn_obs,
                    u_prev=u_prev,
                )
            else:
                u_nom = lqr.compute_control(
                    belief_state,
                    float(active_traj.x[target_idx]),
                    float(active_traj.y[target_idx]),
                    float(active_traj.theta[target_idx]),
                    float(active_traj.v[target_idx]),
                    float(active_traj.omega[target_idx]),
                )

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
            ctrl_time_total += time.perf_counter() - t_c0
            u_prev = (v_s, w_s)

            # Honest ground-truth clearance evaluation
            true_clr, _, _ = true_world_obstacles.query_clearance_and_grad(
                rover.state[:2], robot_radius=rover_cfg.radius, search_margin=0.8
            )
            if dyn_obs is not None and len(dyn_obs[0]) > 0:
                d_centers, _, d_radii = dyn_obs
                d_dists = np.hypot(d_centers[:, 0] - rover.state[0], d_centers[:, 1] - rover.state[1])
                min_d_clr = float(np.min(d_dists - (rover_cfg.radius + d_radii)))
                dyn_clr_log.append(min_d_clr)
                true_clr = min(true_clr, min_d_clr)

            d_goal = float(np.hypot(rover.state[0] - goal[0], rover.state[1] - goal[1]))
            u_safe_log.append((v_s, w_s))
            clr_log.append(true_clr)
            dist_goal_log.append(d_goal)
            cbf_flags.append(intervened)

            rover.step(v_s, w_s, dt)
            if odom_sim is not None:
                odom_sim.propagate(rover.v_act, rover.omega_act, dt)

            if d_goal < 0.45:
                success = True
                reason_stop = "goal_reached"
                if (not keyframe_rgb) or (t_cur - keyframe_rgb[-1][0] > 0.25):
                    tag_end = f"t={t_cur:.1f}s | GOAL_REACHED"
                    keyframe_rgb.append((t_cur, np.clip(rgb_frame, 0.0, 1.0), tag_end))
                break

            # Real-time RTF=1.0 pacing when running non-blocking threaded VLM inference on fast GPUs
            if async_planner.mode == "threaded" and vcfg.backend != "mock":
                remain_s = dt - (time.perf_counter() - t_step_wall0)
                if remain_s > 0.0:
                    time.sleep(remain_s)
    finally:
        async_planner.close()

    n_steps = len(states_log)
    t_arr = np.arange(n_steps, dtype=np.float64) * dt
    states_arr = np.asarray(states_log, dtype=np.float64)
    u_safe_arr = np.asarray(u_safe_log, dtype=np.float64)
    clr_arr = np.asarray(clr_log, dtype=np.float64)
    dgoal_arr = np.asarray(dist_goal_log, dtype=np.float64)
    cbf_arr = np.asarray(cbf_flags, dtype=bool)

    path_len = float(np.sum(np.hypot(np.diff(states_arr[:, 0]), np.diff(states_arr[:, 1])))) if n_steps > 1 else 0.0
    final_err = float(np.hypot(states_arr[-1, 0] - goal[0], states_arr[-1, 1] - goal[1]))
    final_perc = depth_mapper.get_perceived_obstacles()
    avg_slow_ms = (
        float(np.mean(async_planner.stats.latencies_ms))
        if async_planner.stats.latencies_ms
        else (vla.total_latency_ms / max(vla.num_calls, 1))
    )

    res = V4EpisodeResult(
        label=label,
        scene_name=scene_id,
        instruction=task_text,
        backend=vcfg.backend,
        renderer_backend=renderer.backend,
        async_mode=async_planner.mode,
        sim_latency_s=acfg.sim_latency_s,
        use_cbf=use_cbf,
        success=success,
        reason_stop=reason_stop,
        t=t_arr,
        states=states_arr,
        u_safe=u_safe_arr,
        clearance=clr_arr,
        dyn_clearance=np.asarray(dyn_clr_log, dtype=np.float64) if dyn_clr_log else None,
        dist_to_goal=dgoal_arr,
        cbf_intervened=cbf_arr,
        watchdog_states=watchdog_log,
        watchdog_degraded_steps=async_planner.stats.degraded_steps,
        watchdog_estop_steps=async_planner.stats.estop_steps,
        slow_times=np.asarray(slow_times, dtype=np.float64),
        slow_actions=slow_actions,
        slow_poses=slow_poses,
        keyframe_rgb=keyframe_rgb,
        loc_pos_err=np.asarray(loc_err_log, dtype=np.float64) if loc_err_log else None,
        path_length_m=path_len,
        final_goal_err_m=final_err,
        min_clearance_m=float(np.min(clr_arr)),
        collision_steps=int(np.sum(clr_arr < 0.0)),
        cbf_interventions=int(np.sum(cbf_arr)),
        avg_fast_ctrl_ms=(ctrl_time_total / max(n_steps, 1)) * 1000.0,
        avg_render_ms=(render_time_total / max(n_steps, 1)) * 1000.0,
        avg_slow_vla_ms=avg_slow_ms,
        vla_parse_rate=float(vla.num_parse_ok / max(vla.num_calls, 1)),
        reanchored_count=async_planner.stats.reanchored_count,
        dropped_outage_count=async_planner.stats.dropped_outage,
        perceived_voxels=len(final_perc.centers),
        bounds=bounds,
        start=start,
        goal=goal,
        obstacles_2d=obstacles_2d,
        extra_obstacles=extra_obs,
        perceived_obstacles=final_perc,
        dyn_manager=dyn_manager,
    )

    if verbose:
        print(
            f"[{res.label}] Success={res.success} ({res.reason_stop}) | Steps={n_steps} ({t_arr[-1]:.1f}s) | "
            f"Path={res.path_length_m:.2f}m | GoalErr={res.final_goal_err_m:.3f}m | "
            f"MinClr={res.min_clearance_m:.4f}m | Collisions={res.collision_steps} | "
            f"CBF={res.cbf_interventions}/{n_steps} | WD(deg/stop)={res.watchdog_degraded_steps}/{res.watchdog_estop_steps} | "
            f"Fast={res.avg_fast_ctrl_ms:.2f}ms ({1000.0/max(res.avg_fast_ctrl_ms, 1e-6):.0f}Hz) | "
            f"SlowVLA={res.avg_slow_vla_ms:.1f}ms (mode={res.async_mode}, reanch={res.reanchored_count}) | "
            f"Renderer={res.renderer_backend}"
        )

    if save_dashboard is not None:
        render_v4_dashboard(res, save_dashboard)
    if save_trace_json is not None:
        export_v4_trace_json(res, save_trace_json)
    return res


def export_v4_trace_json(res: V4EpisodeResult, out_path: Path) -> Path:
    """Save compact JSON summary of slow-system VLA decisions, Watchdog stats, and metrics."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "label": res.label,
        "scene": res.scene_name,
        "instruction": res.instruction,
        "vla_backend": res.backend,
        "renderer_backend": res.renderer_backend,
        "async_mode": res.async_mode,
        "sim_latency_s": res.sim_latency_s,
        "use_cbf": res.use_cbf,
        "metrics": {
            "success": res.success,
            "reason_stop": res.reason_stop,
            "path_length_m": round(res.path_length_m, 3),
            "final_goal_err_m": round(res.final_goal_err_m, 4),
            "min_clearance_m": round(res.min_clearance_m, 4),
            "collision_steps": res.collision_steps,
            "cbf_interventions": res.cbf_interventions,
            "watchdog_degraded_steps": res.watchdog_degraded_steps,
            "watchdog_estop_steps": res.watchdog_estop_steps,
            "reanchored_count": res.reanchored_count,
            "dropped_outage_count": res.dropped_outage_count,
            "avg_fast_ctrl_ms": round(res.avg_fast_ctrl_ms, 3),
            "avg_render_ms": round(res.avg_render_ms, 3),
            "avg_slow_vla_ms": round(res.avg_slow_vla_ms, 3),
            "vla_parse_rate": round(res.vla_parse_rate, 4),
            "perceived_voxels": res.perceived_voxels,
        },
        "slow_decisions": [
            {
                "t": round(float(t_s), 2),
                "pose": [round(float(v), 3) for v in pose],
                "subgoal": act.subgoal_name,
                "semantic_action": act.semantic_action,
                "target_speed": round(float(act.target_speed), 2),
                "waypoints_ego": np.round(act.waypoints_ego, 3).tolist(),
                "reasoning": act.reasoning,
                "latency_ms": round(float(act.latency_ms), 2),
                "parse_ok": act.parse_ok,
            }
            for t_s, pose, act in zip(res.slow_times, res.slow_poses, res.slow_actions)
        ],
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def _shade_status_intervals(
    ax: plt.Axes,
    t_arr: np.ndarray,
    statuses: List[str],
    target_status: str,
    color: str,
    alpha: float,
    label: str,
) -> None:
    """Shade contiguous time spans matching `target_status` on a timeline axis."""
    if len(t_arr) == 0 or len(statuses) != len(t_arr):
        return
    labeled = False
    in_span = False
    t_start = 0.0
    for idx, st in enumerate(statuses):
        if st == target_status and not in_span:
            in_span = True
            t_start = float(t_arr[idx])
        elif st != target_status and in_span:
            ax.axvspan(t_start, float(t_arr[idx]), color=color, alpha=alpha, label=None if labeled else label)
            labeled = True
            in_span = False
    if in_span:
        ax.axvspan(t_start, float(t_arr[-1]), color=color, alpha=alpha, label=None if labeled else label)


def render_v4_dashboard(res: V4EpisodeResult, save_path: Path) -> Path:
    """Render a 4-panel V4 Fast-Slow navigation summary dashboard with Watchdog outage shading."""
    matplotlib.use("Agg", force=True)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(15, 10), dpi=130)
    fig.patch.set_facecolor("#FAFAFA")

    # 1. Top-Left: 2D Map + Slow VLA Waypoint Ribbons + Rover Trajectory
    ax2d = fig.add_subplot(2, 2, 1)
    _draw_2d_gaussians(ax2d, res.obstacles_2d)
    if res.extra_obstacles is not None and len(res.extra_obstacles.centers) > 0:
        _draw_2d_gaussians(ax2d, res.extra_obstacles, edge_color="#B22222", alpha_scale=0.55)
    if res.perceived_obstacles is not None and len(res.perceived_obstacles.centers) > 0:
        ax2d.scatter(
            res.perceived_obstacles.centers[:, 0],
            res.perceived_obstacles.centers[:, 1],
            color="#00C8FF",
            edgecolors="#004E66",
            s=22,
            zorder=6,
            label="M2 Depth Perceived",
        )
    if res.dyn_manager is not None and getattr(res.dyn_manager, "count", 0) > 0:
        for i, sp in enumerate(res.dyn_manager.specs):
            ax2d.plot(
                [sp.p_start[0], sp.p_end[0]],
                [sp.p_start[1], sp.p_end[1]],
                "-.",
                color=sp.color,
                linewidth=1.8,
                alpha=0.8,
                label="4D Moving AGV Patrol" if i == 0 else None,
            )

    for idx, (pose, act) in enumerate(zip(res.slow_poses, res.slow_actions)):
        if idx % 2 != 0:
            continue
        wps = np.vstack([pose[:2], act.waypoints_world])
        ax2d.plot(
            wps[:, 0],
            wps[:, 1],
            "-",
            color="#17BECF",
            linewidth=1.4,
            alpha=0.55,
            zorder=4,
            label="VLA Local Waypoints (Slow)" if idx == 0 else None,
        )
        ax2d.scatter(
            act.waypoints_world[-1, 0],
            act.waypoints_world[-1, 1],
            color="#17BECF",
            s=12,
            alpha=0.65,
            zorder=4,
        )

    ax2d.plot(
        res.states[:, 0], res.states[:, 1], "-", color="#D62728", linewidth=2.0, label="Rover Executed Path", zorder=5
    )
    if np.any(res.cbf_intervened):
        ax2d.scatter(
            res.states[res.cbf_intervened, 0],
            res.states[res.cbf_intervened, 1],
            color="#FF8C00",
            s=18,
            zorder=6,
            label="CBF-QP Active",
        )

    ax2d.scatter([res.start[0]], [res.start[1]], color="#2CA02C", s=70, zorder=8, label="Start")
    ax2d.scatter([res.goal[0]], [res.goal[1]], color="#FF7F0E", s=120, marker="*", zorder=8, label="Goal")
    ax2d.set_xlim(res.bounds[0], res.bounds[1])
    ax2d.set_ylim(res.bounds[2], res.bounds[3])
    ax2d.set_aspect("equal")
    ax2d.grid(True, linestyle=":", alpha=0.5)
    ax2d.set_xlabel("X (m)")
    ax2d.set_ylabel("Y (m)")
    ax2d.set_title(f"V4 Fast-Slow ({res.label} | {res.async_mode} | {res.backend.upper()} -> MPPI+CBF)")
    ax2d.legend(loc="upper left", fontsize=7.5, framealpha=0.88)

    # 2. Top-Right: 2x2 Mosaic of FPV Keyframes uniformly sampled across the full episode
    gs_sub = fig.add_gridspec(2, 2, left=0.54, right=0.97, top=0.93, bottom=0.54, wspace=0.08, hspace=0.22)
    if len(res.keyframe_rgb) > 4:
        pick_idx = np.linspace(0, len(res.keyframe_rgb) - 1, 4, dtype=int)
        frames_show = [res.keyframe_rgb[int(j)] for j in pick_idx]
    else:
        frames_show = list(res.keyframe_rgb)
    for i in range(4):
        ax_k = fig.add_subplot(gs_sub[i // 2, i % 2])
        if i < len(frames_show):
            _, rgb_f, caption = frames_show[i]
            ax_k.imshow(rgb_f)
            ax_k.set_title(caption, fontsize=8.0)
        else:
            ax_k.set_facecolor("#EEEEEE")
        ax_k.set_xticks([])
        ax_k.set_yticks([])

    # 3. Bottom-Left: Clearance & Goal Progress
    ax_clr = fig.add_subplot(2, 2, 3)
    ax_clr.plot(res.t, res.clearance, color="#2CA02C", linewidth=1.8, label="Min Obstacle Clearance (m)")
    ax_clr.axhline(0.10, color="#FF8C00", linestyle=":", linewidth=1.2, label="Tight Margin (0.10 m)")
    ax_clr.axhline(0.0, color="#D62728", linestyle="--", linewidth=1.3, label="Collision Boundary (0 m)")
    ax_clr.fill_between(res.t, 0.0, res.clearance, where=res.clearance > 0, color="#2CA02C", alpha=0.08)
    ax_clr.fill_between(res.t, res.clearance, 0.0, where=res.clearance < 0, color="#D62728", alpha=0.20)
    ax_clr.set_xlabel("Time (s)")
    ax_clr.set_ylabel("Clearance (m)")
    ax_clr.set_title("Fast-System Safety Clearance & Goal Distance")
    ax_clr.grid(True, linestyle=":", alpha=0.5)

    ax_g = ax_clr.twinx()
    ax_g.plot(res.t, res.dist_to_goal, "--", color="#1F77B4", linewidth=1.5, alpha=0.85, label="Distance to Goal (m)")
    ax_g.set_ylabel("Distance to Goal (m)", color="#1F77B4")
    ax_g.tick_params(axis="y", labelcolor="#1F77B4")

    h1, l1 = ax_clr.get_legend_handles_labels()
    h2, l2 = ax_g.get_legend_handles_labels()
    ax_clr.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.5, framealpha=0.88)

    # 4. Bottom-Right: Control Commands, Slow-Loop Cadence & Watchdog Outage Windows
    ax_cmd = fig.add_subplot(2, 2, 4)
    _shade_status_intervals(
        ax_cmd, res.t, res.watchdog_states, WatchdogStatus.STALE_DEGRADED, "#FFD580", 0.28, "Watchdog Degraded"
    )
    _shade_status_intervals(
        ax_cmd, res.t, res.watchdog_states, WatchdogStatus.FAILED_SAFE_STOP, "#E6A8B8", 0.36, "Watchdog Safe-Stop"
    )
    a_lat = res.u_safe[:, 0] * res.u_safe[:, 1]
    ax_cmd.plot(res.t, res.u_safe[:, 0], color="#1F77B4", linewidth=1.7, label="v_cmd (m/s)")
    ax_cmd.plot(res.t, res.u_safe[:, 1], color="#D62728", linewidth=1.5, label="omega_cmd (rad/s)")
    ax_cmd.plot(res.t, a_lat, color="#7A3EB1", linewidth=1.2, alpha=0.75, label="a_lat = v*w (m/s^2)")
    for idx_s, ts in enumerate(res.slow_times):
        ax_cmd.axvline(
            ts,
            color="#17BECF",
            linestyle=":",
            linewidth=0.75,
            alpha=0.45,
            label="Slow VLA Tick" if idx_s == 0 else None,
        )
    if np.any(res.cbf_intervened):
        ax_cmd.scatter(
            res.t[res.cbf_intervened],
            res.u_safe[res.cbf_intervened, 0],
            color="#FF8C00",
            s=16,
            zorder=5,
            label="CBF Intervened",
        )
    stats = "\n".join(
        [
            f"Success: {res.success} ({res.reason_stop})",
            f"Min Clearance: {res.min_clearance_m:.3f} m (Col: {res.collision_steps})",
            f"Path: {res.path_length_m:.2f} m | Goal Err: {res.final_goal_err_m:.3f} m",
            f"Fast Ctrl: {res.avg_fast_ctrl_ms:.2f} ms ({1000.0/max(res.avg_fast_ctrl_ms, 1e-6):.0f} Hz)",
            f"Slow VLA: {res.avg_slow_vla_ms:.1f} ms | Mode: {res.async_mode}",
            f"WD Deg/Stop: {res.watchdog_degraded_steps}/{res.watchdog_estop_steps} | CBF: {res.cbf_interventions}",
        ]
    )
    ax_cmd.text(
        0.02,
        0.04,
        stats,
        transform=ax_cmd.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#CCCCCC", alpha=0.92),
    )
    ax_cmd.set_xlabel("Time (s)")
    ax_cmd.set_ylabel("Command / Accel")
    ax_cmd.set_title("Fast-System Control Commands, Slow Cadence & Watchdog")
    ax_cmd.grid(True, linestyle=":", alpha=0.5)
    ax_cmd.legend(loc="upper right", fontsize=7.2, framealpha=0.88)

    fig.suptitle(
        f"3DGS + VLA Fast-Slow Closed-Loop Navigation  |  Task: {res.instruction[:92]}...",
        fontsize=10.5,
        y=0.985,
    )
    fig.subplots_adjust(left=0.06, right=0.97, top=0.93, bottom=0.07, wspace=0.22, hspace=0.26)
    fig.savefig(save_path)
    plt.close(fig)
    print(f"[V4 Dashboard] Saved: {save_path.resolve()}")
    return save_path


def run_monte_carlo_benchmark(
    num_episodes: int = 6,
    scene_name: str = "warehouse",
    vla_cfg: Optional[VLAConfig] = None,
    controller_name: str = "mppi",
    use_cbf: bool = True,
    async_mode: str = "sim_delayed",
    sim_latency_s: float = 0.40,
    dynamic_obstacles: bool = True,
    renderer_backend: str = "auto",
    seed_base: int = 100,
    out_dir: Path = Path("outputs"),
) -> dict:
    """Run randomized multi-seed Monte-Carlo robustness evaluation for industrial safety metrics."""
    print(
        f"\n=== V4 Monte-Carlo Stress Benchmark ({num_episodes} episodes | scene={scene_name} | "
        f"ctrl={controller_name} | cbf={use_cbf} | mode={async_mode} | latency={sim_latency_s:.2f}s | dyn={dynamic_obstacles}) ==="
    )
    rng = np.random.default_rng(seed_base)
    results: List[V4EpisodeResult] = []
    vcfg_base = vla_cfg if vla_cfg is not None else VLAConfig(backend="mock")
    shared_vla = VLAPlanner(cfg=vcfg_base, scene_name=scene_name) if vcfg_base.backend == "local_hf" else None
    if shared_vla is not None:
        shared_vla.warmup()

    for i in range(num_episodes):
        ep_seed = seed_base + i
        unmapped_n = int(rng.integers(0, 2))
        jitter = (
            float(rng.uniform(-0.15, 0.15)),
            float(rng.uniform(-0.15, 0.15)),
            float(rng.uniform(-0.20, 0.20)),
        )
        phase = float(rng.uniform(0.0, 10.0))
        wd_cfg = (
            WatchdogConfig(stale_warn_s=4.0, hard_timeout_s=7.5, max_consecutive_failures=4)
            if (vcfg_base.backend == "local_hf" and async_mode == "threaded")
            else WatchdogConfig()
        )
        acfg = AsyncRuntimeConfig(
            mode=async_mode,
            slow_period_s=vcfg_base.slow_period_s,
            sim_latency_s=sim_latency_s,
            watchdog=wd_cfg,
            seed=ep_seed,
        )
        ep_vcfg = VLAConfig(
            backend=vcfg_base.backend,
            api_url=vcfg_base.api_url,
            api_key=vcfg_base.api_key,
            model_name=vcfg_base.model_name,
            lora_path=vcfg_base.lora_path,
            slow_period_s=vcfg_base.slow_period_s,
            mock_noise_std=vcfg_base.mock_noise_std,
            mock_hallucination_prob=vcfg_base.mock_hallucination_prob,
            mock_seed=ep_seed,
        )
        res = run_v4_episode(
            scene_name=scene_name,
            vla_cfg=ep_vcfg,
            async_cfg=acfg,
            controller_name=controller_name,
            use_cbf=use_cbf,
            dynamic_obstacles=dynamic_obstacles,
            dyn_phase_offset=phase,
            unmapped_count=unmapped_n,
            unmapped_seed=ep_seed,
            init_jitter=jitter,
            renderer_backend=renderer_backend,
            shared_vla=shared_vla,
            label=f"MC-{i + 1:02d} (seed={ep_seed}, unmap={unmapped_n})",
            verbose=True,
            save_dashboard=(out_dir / "mc01_dashboard.png") if i == 0 else None,
            save_trace_json=(out_dir / "mc01_trace.json") if i == 0 else None,
        )
        results.append(res)

    min_clrs = np.array([r.min_clearance_m for r in results], dtype=np.float64)
    path_lens = np.array([r.path_length_m for r in results], dtype=np.float64)
    fast_hz = np.array([1000.0 / max(r.avg_fast_ctrl_ms, 1e-6) for r in results], dtype=np.float64)
    vla_lat = np.array([r.avg_slow_vla_ms for r in results], dtype=np.float64)

    summary = {
        "num_episodes": num_episodes,
        "scene": scene_name,
        "controller": controller_name,
        "use_cbf": use_cbf,
        "vla_backend": vcfg_base.backend,
        "vla_model": vcfg_base.model_name,
        "lora_path": vcfg_base.lora_path,
        "async_mode": async_mode,
        "sim_latency_s": sim_latency_s,
        "dynamic_obstacles": dynamic_obstacles,
        "success_count": int(sum(r.success for r in results)),
        "success_rate": float(np.mean([1.0 if r.success else 0.0 for r in results])),
        "zero_collision_rate": float(np.mean([1.0 if r.collision_steps == 0 else 0.0 for r in results])),
        "total_collision_steps": int(sum(r.collision_steps for r in results)),
        "min_clearance_worst_m": float(np.min(min_clrs)),
        "min_clearance_p05_m": float(np.percentile(min_clrs, 5)),
        "mean_path_length_m": float(np.mean(path_lens)),
        "mean_fast_hz": float(np.mean(fast_hz)),
        "mean_vla_latency_ms": float(np.mean(vla_lat)),
        "watchdog_estop_episodes": int(sum(1 for r in results if r.watchdog_estop_steps > 0)),
        "episodes": [
            {
                "label": r.label,
                "success": r.success,
                "reason_stop": r.reason_stop,
                "path_length_m": round(r.path_length_m, 3),
                "min_clearance_m": round(r.min_clearance_m, 4),
                "collision_steps": r.collision_steps,
                "cbf_interventions": r.cbf_interventions,
                "reanchored_count": r.reanchored_count,
                "watchdog_estop_steps": r.watchdog_estop_steps,
            }
            for r in results
        ],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "v4_monte_carlo_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2-panel industrial robustness summary figure
    matplotlib.use("Agg", force=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=130)
    x_idx = np.arange(1, num_episodes + 1)

    ax0 = axes[0]
    bar_cols = ["#2CA02C" if r.collision_steps == 0 else "#D62728" for r in results]
    ax0.bar(x_idx, min_clrs, color=bar_cols, alpha=0.85, edgecolor="#222222", linewidth=0.7, label="Episode Min Clearance (m)")
    ax0.axhline(0.10, color="#FF8C00", linestyle=":", linewidth=1.3, label="Tight Margin (0.10 m)")
    ax0.axhline(0.0, color="#D62728", linestyle="--", linewidth=1.3, label="Collision Boundary (0 m)")
    ax0.set_xticks(x_idx)
    ax0.set_xticklabels([f"EP{i}" for i in x_idx])
    ax0.set_ylabel("Min Obstacle Clearance (m)")
    ax0.set_title(
        f"Per-Episode Safety Margin (Zero-Col: {summary['zero_collision_rate']:.0%}, Worst: {summary['min_clearance_worst_m']:.3f} m)"
    )
    ax0.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax0.legend(loc="upper right", fontsize=8.0, framealpha=0.90)

    ax1 = axes[1]
    p_cols = ["#1F77B4" if r.success else "#9467BD" for r in results]
    ax1.bar(x_idx, path_lens, color=p_cols, alpha=0.85, edgecolor="#222222", linewidth=0.7, label="Executed Path Length (m)")
    ax1.axhline(summary["mean_path_length_m"], color="#333333", linestyle="--", linewidth=1.2, label=f"Mean ({summary['mean_path_length_m']:.2f} m)")
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels([f"EP{i}" for i in x_idx])
    ax1.set_ylabel("Path Length (m)")
    ax1.set_title(
        f"Mission Completion (Success: {summary['success_count']}/{num_episodes}, Mean Fast Loop: {summary['mean_fast_hz']:.0f} Hz)"
    )
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=8.0, framealpha=0.90)

    fig.suptitle(
        f"V4 Monte-Carlo Robustness ({scene_name} | {async_mode} latency={sim_latency_s:.2f}s | DynAGV={dynamic_obstacles})",
        fontsize=11.0,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    png_path = out_dir / "v4_monte_carlo_summary.png"
    fig.savefig(png_path)
    plt.close(fig)

    print(
        f"\n[Monte-Carlo Summary] Success={summary['success_count']}/{num_episodes} "
        f"({summary['success_rate']:.0%}) | Zero-Col={summary['zero_collision_rate']:.0%} "
        f"(total_col_steps={summary['total_collision_steps']}) | "
        f"WorstClr={summary['min_clearance_worst_m']:.4f}m | P05Clr={summary['min_clearance_p05_m']:.4f}m | "
        f"MeanHz={summary['mean_fast_hz']:.0f}Hz | EStopEps={summary['watchdog_estop_episodes']}"
    )
    print(f"[Monte-Carlo Saved] {png_path.resolve()} | {json_path.resolve()}")
    return summary


def run_cbf_safety_ablation(
    scene_name: str = "warehouse",
    renderer_backend: str = "auto",
    out_png: Path = Path("outputs") / "v4_cbf_ablation.png",
) -> List[V4EpisodeResult]:
    """Strict single-variable M4-2 ablation: Zero-Shot Hallucinating VLA with CBF-QP ON vs OFF."""
    print("\n=== M4-2 Strict Single-Variable Ablation: Imperfect Zero-Shot VLA (CBF-QP ON vs OFF) ===")
    cfg_noisy_on = VLAConfig(backend="mock", mock_noise_std=0.22, mock_hallucination_prob=0.28, mock_seed=2026)
    cfg_noisy_off = VLAConfig(backend="mock", mock_noise_std=0.22, mock_hallucination_prob=0.28, mock_seed=2026)
    cfg_mppi_on = VLAConfig(backend="mock", mock_noise_std=0.22, mock_hallucination_prob=0.28, mock_seed=2026)

    res_lqr_off = run_v4_episode(
        scene_name=scene_name,
        vla_cfg=cfg_noisy_off,
        controller_name="lqr",
        use_cbf=False,
        dynamic_obstacles=True,
        renderer_backend=renderer_backend,
        label="Noisy-VLA + LQR (CBF OFF)",
    )
    res_lqr_on = run_v4_episode(
        scene_name=scene_name,
        vla_cfg=cfg_noisy_on,
        controller_name="lqr",
        use_cbf=True,
        dynamic_obstacles=True,
        renderer_backend=renderer_backend,
        label="Noisy-VLA + LQR + CBF-QP (ON)",
    )
    res_mppi_on = run_v4_episode(
        scene_name=scene_name,
        vla_cfg=cfg_mppi_on,
        controller_name="mppi",
        use_cbf=True,
        dynamic_obstacles=True,
        renderer_backend=renderer_backend,
        label="Noisy-VLA + GPU-MPPI + CBF-QP (ON)",
    )

    matplotlib.use("Agg", force=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=130)

    ax0 = axes[0]
    _draw_2d_gaussians(ax0, res_mppi_on.obstacles_2d, alpha_scale=0.55)
    ax0.plot(res_lqr_off.states[:, 0], res_lqr_off.states[:, 1], "--", color="#D62728", linewidth=1.8, label="Noisy-VLA + LQR (CBF OFF)")
    ax0.plot(res_lqr_on.states[:, 0], res_lqr_on.states[:, 1], "-", color="#FF7F0E", linewidth=1.8, label="Noisy-VLA + LQR + CBF-QP (ON)")
    ax0.plot(res_mppi_on.states[:, 0], res_mppi_on.states[:, 1], "-", color="#1F77B4", linewidth=2.1, label="Noisy-VLA + GPU-MPPI + CBF-QP (ON)")
    ax0.scatter([res_mppi_on.start[0]], [res_mppi_on.start[1]], color="#2CA02C", s=65, zorder=8, label="Start")
    ax0.scatter([res_mppi_on.goal[0]], [res_mppi_on.goal[1]], color="#FF7F0E", s=110, marker="*", zorder=8, label="Goal")
    ax0.set_xlim(res_mppi_on.bounds[0], res_mppi_on.bounds[1])
    ax0.set_ylim(res_mppi_on.bounds[2], res_mppi_on.bounds[3])
    ax0.set_aspect("equal")
    ax0.grid(True, linestyle=":", alpha=0.5)
    ax0.set_xlabel("X (m)")
    ax0.set_ylabel("Y (m)")
    ax0.set_title("Executed Trajectories under Noisy / Hallucinating VLA")
    ax0.legend(loc="upper left", fontsize=8.0, framealpha=0.90)

    ax1 = axes[1]
    ax1.plot(res_lqr_off.t, res_lqr_off.clearance, "--", color="#D62728", linewidth=1.7, label=f"Noisy-VLA + LQR (CBF OFF) [Col={res_lqr_off.collision_steps}]")
    ax1.plot(res_lqr_on.t, res_lqr_on.clearance, "-", color="#FF7F0E", linewidth=1.7, label=f"Noisy-VLA + LQR + CBF-QP (ON) [Col={res_lqr_on.collision_steps}]")
    ax1.plot(res_mppi_on.t, res_mppi_on.clearance, "-", color="#1F77B4", linewidth=2.0, label=f"Noisy-VLA + GPU-MPPI + CBF-QP (ON) [Col={res_mppi_on.collision_steps}]")
    ax1.axhline(0.0, color="#222222", linestyle="--", linewidth=1.2, label="Collision Boundary (0 m)")
    ax1.fill_between(res_lqr_off.t, res_lqr_off.clearance, 0.0, where=res_lqr_off.clearance < 0, color="#D62728", alpha=0.18)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Min Obstacle Clearance (m)")
    ax1.set_title("Single-Variable Safety Ablation (Same VLA Seed & Dynamic AGVs)")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right", fontsize=8.0, framealpha=0.90)

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    print(f"[M4-2 Ablation] Saved comparison plot: {out_png.resolve()}")
    return [res_lqr_off, res_lqr_on, res_mppi_on]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V4 Fast-Slow (3DGS + Async VLA + Watchdog + MPPI/CBF-QP) Runner")
    parser.add_argument("--ply", type=str, default=None, help="Optional real 3DGS .ply scene path")
    parser.add_argument("--scene", type=str, default="warehouse", choices=["warehouse", "courtyard"])
    parser.add_argument("--instruction", type=str, default=None, help="Natural-language multi-step mission")
    parser.add_argument("--vla-backend", type=str, default="mock", choices=["mock", "remote_api", "local_hf"])
    parser.add_argument("--vla-url", type=str, default="http://127.0.0.1:8000/v1/chat/completions")
    parser.add_argument("--vla-model", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--lora-path", type=str, default=None, help="Optional M4-3 LoRA adapter directory")
    parser.add_argument("--slow-period", type=float, default=0.64, help="Slow VLA period in seconds")
    parser.add_argument("--async-mode", type=str, default="sync", choices=["sync", "threaded", "sim_delayed"])
    parser.add_argument("--sim-latency", type=float, default=0.0, help="Artificial slow-VLA delay (s) for sim_delayed")
    parser.add_argument(
        "--sim-outage",
        type=float,
        nargs=2,
        default=None,
        metavar=("T0", "T1"),
        help="Optional outage window [T0, T1] seconds to stress-test Watchdog fail-safe & recovery",
    )
    parser.add_argument("--mock-noise", type=float, default=0.0, help="Mock VLA waypoint Gaussian noise std (m)")
    parser.add_argument("--mock-hallucination", type=float, default=0.0, help="Mock VLA hallucination rate [0,1]")
    parser.add_argument("--controller", type=str, default="mppi", choices=["mppi", "lqr"])
    parser.add_argument("--no-cbf", action="store_true", help="Disable fast-system CBF-QP safety filter")
    parser.add_argument("--dynamic-obstacles", action="store_true", help="Enable V3 4D moving AGV cluster")
    parser.add_argument("--unmapped-count", type=int, default=0, help="Unmapped static crates discovered by M2 depth")
    parser.add_argument("--odom-drift", action="store_true", help="Enable wheel odometry drift")
    parser.add_argument("--splat-loc", action="store_true", help="Enable M3 Splat-Loc visual pose refinement")
    parser.add_argument("--renderer", type=str, default="auto", choices=["auto", "gsplat", "torch"])
    parser.add_argument("--align-ground", action="store_true", help="Auto RANSAC ground leveling for --ply")
    parser.add_argument("--voxel-size", type=float, default=None, help="3D voxel downsample size for --ply")
    parser.add_argument("--scale-factor", type=float, default=1.0, help="Optional metric scale multiplier for --ply")
    parser.add_argument("--auto-scale", action="store_true", help="Auto-calibrate uncalibrated COLMAP --ply room scale")
    parser.add_argument("--up-hint", type=float, nargs=3, default=None, metavar=("UX", "UY", "UZ"), help="Optional up-axis hint for --align-ground")
    parser.add_argument("--start", type=float, nargs=2, default=None, metavar=("X", "Y"), help="Optional start (x, y) override")
    parser.add_argument("--goal", type=float, nargs=2, default=None, metavar=("X", "Y"), help="Optional goal (x, y) override")
    parser.add_argument("--ablation", action="store_true", help="Run M4-2 CBF-QP ON vs OFF single-variable ablation")
    parser.add_argument("--monte-carlo", type=int, default=0, help="Run N-episode randomized Monte-Carlo stress bench")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"), help="Directory for output plots & JSON reports")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    vcfg = VLAConfig(
        backend=args.vla_backend,
        api_url=args.vla_url,
        model_name=args.vla_model,
        lora_path=args.lora_path,
        slow_period_s=args.slow_period,
        mock_noise_std=args.mock_noise,
        mock_hallucination_prob=args.mock_hallucination,
    )
    if args.ablation:
        run_cbf_safety_ablation(
            scene_name=args.scene,
            renderer_backend=args.renderer,
            out_png=args.out_dir / "v4_cbf_ablation.png",
        )
    elif args.monte_carlo > 0:
        run_monte_carlo_benchmark(
            num_episodes=args.monte_carlo,
            scene_name=args.scene,
            vla_cfg=vcfg,
            controller_name=args.controller,
            use_cbf=not args.no_cbf,
            async_mode=args.async_mode,
            sim_latency_s=args.sim_latency,
            dynamic_obstacles=args.dynamic_obstacles,
            renderer_backend=args.renderer,
            out_dir=args.out_dir,
        )
    else:
        outage_win = (float(args.sim_outage[0]), float(args.sim_outage[1])) if args.sim_outage else None
        wd_cfg = (
            WatchdogConfig(stale_warn_s=4.0, hard_timeout_s=7.5, max_consecutive_failures=4)
            if (args.vla_backend == "local_hf" and args.async_mode == "threaded")
            else WatchdogConfig()
        )
        acfg = AsyncRuntimeConfig(
            mode=args.async_mode,
            slow_period_s=args.slow_period,
            sim_latency_s=args.sim_latency,
            sim_outage_window=outage_win,
            watchdog=wd_cfg,
        )
        run_v4_episode(
            ply_path=args.ply,
            scene_name=args.scene,
            instruction=args.instruction,
            vla_cfg=vcfg,
            async_cfg=acfg,
            controller_name=args.controller,
            use_cbf=not args.no_cbf,
            dynamic_obstacles=args.dynamic_obstacles,
            unmapped_count=args.unmapped_count,
            odom_drift=args.odom_drift,
            use_splat_loc=args.splat_loc,
            renderer_backend=args.renderer,
            align_ground=args.align_ground,
            voxel_size=args.voxel_size,
            scale_factor=args.scale_factor,
            auto_scale=args.auto_scale,
            up_hint=tuple(args.up_hint) if args.up_hint is not None else None,
            start_override=tuple(args.start) if args.start is not None else None,
            goal_override=tuple(args.goal) if args.goal is not None else None,
            save_dashboard=args.out_dir / "v4_closed_loop_summary.png",
            save_trace_json=args.out_dir / "v4_closed_loop_trace.json",
        )
