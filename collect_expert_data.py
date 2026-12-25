"""M4-3: Automated Expert Trajectory & DAgger Corrective Data Collector for Navigation VLA.

Generates prompt-consistent `(FPV 3DGS RGB + Natural-Language Instruction -> Local Ego Waypoint JSON)`
datasets under `D:\\运控学习\\data\\` ready for `remote_4090/train_vla_lora.py`:

1. `--mode expert`:
   - Runs privileged `A* + shortcut + CubicSpline + GPU-MPPI + CBF-QP` teacher episodes across
     randomized scenes, `(start, goal)` routes, unmapped crates, 4D moving AGV phases, and
     initial pose offsets.
   - Enforces a strict quality gate (`collision_steps == 0` and `final_goal_err <= 0.40 m`).
   - Renders FPV RGB + depth in a single pass ONLY on sampled keyframes of accepted episodes
     for high throughput on both local RTX 3060 and remote RTX 4090 (`gsplat`).
   - Splits outputs **episode-disjoint** into `train.jsonl` (90%) and `val.jsonl` (10%).

2. `--mode dagger`:
   - Runs the student VLA (`mock` / `remote_api` / `local_hf` + optional LoRA) closed-loop inside
     the `CBF-QP` safety shield (0 collisions during collection).
   - Queries the online `A*` expert from the student's *visited* pose on slow ticks, CBF-QP
     interventions, or path deviations (`> 0.30 m`) to collect corrective supervision.
   - Saves `dagger_round{r}.jsonl` and merges with `train.jsonl` into `train_dagger_r{r}.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from async_vla_runtime import AsyncRuntimeConfig, AsyncSlowPlanner, SensorFrame
from controller import (
    DiffDriveRover,
    GaussianCBFSafetyFilter,
    RoverConfig,
    apply_rate_and_grip_limits,
    wrap_angle,
)
from dynamic_obstacles import create_courtyard_moving_obstacles, create_warehouse_moving_obstacles
from gaussian_scene import (
    GaussianScene,
    ObstacleEllipses2D,
    create_demo_3dgs_scene,
    create_warehouse_3dgs_scene,
    estimate_navigable_bounds,
    load_3dgs_ply,
    project_to_2d_obstacles,
    rasterize_occupancy_grid,
)
from gsplat_renderer import GSplatRenderer
from main import build_unmapped_obstacles_along_path, merge_obstacles, merge_scenes
from mppi_controller import GPU_MPPIController, MPPIConfig
from planner import ReferenceTrajectory, plan_astar, shortcut_path, smooth_and_parameterize
from renderer import CameraConfig
from vla_planner import (
    HistoryStep,
    SemanticLandmark,
    VLAConfig,
    VLAPlanner,
    build_reverse_landmarks,
    build_vla_prompts,
    default_instruction_for_scene,
    format_motion_history,
    format_subgoal_desc,
    parse_vla_json_response,
    summarize_depth_sectors,
    vla_action_to_local_trajectory,
    world_to_ego_waypoints,
)


INSTRUCTION_TEMPLATES: Dict[str, List[str]] = {
    "warehouse": [
        "Pass through Gate 1 (yellow floor threshold in the red wall), turn south around the bottom corridor under the blue wall, weave through the shelving racks, cross Gate 2 in the green wall, and stop at the dispatch bay goal.",
        "Navigate safely through the warehouse maze toward the target goal while avoiding racks, crates, and moving AGVs.",
        "Drive through the indoor warehouse corridors to the destination, taking smooth detours around temporary warning crates and patrolling robots.",
        "先穿过红墙1号门，绕行蓝墙下方走廊，避开货架和移动AGV，穿过2号门后停在目标终点。",
        "沿着仓库通道安全前往目标点，主动绕开前方临时障碍箱和巡航小车。",
    ],
    "courtyard": [
        "Navigate around the red partition wall toward the overhead gantry beam, avoid crates and moving obstacles, and stop at the goal.",
        "Drive smoothly through the indoor courtyard to the target location while keeping safe clearance from pillars and moving AGVs.",
        "在庭院场景中安全避开墙壁、木箱和移动障碍物，平滑驶向目标终点。",
    ],
}

REVERSE_INSTRUCTION_TEMPLATES: Dict[str, List[str]] = {
    "warehouse": [
        "Return from the dispatch bay through Gate 2 in the green wall, weave back through the shelving racks, round the bottom corridor under the blue wall, cross Gate 1 in the red wall, and stop at the starting bay.",
        "从发货区终点出发，穿过绿墙2号门，经货架区绕行蓝墙下方走廊，再穿过红墙1号门返回起点。",
    ],
    "courtyard": [
        "Return from the northeast corner under the overhead gantry beam, go back around the red partition wall, avoid crates and moving AGVs, and stop at the starting point.",
        "从庭院东北角出发，经过横梁并绕回红墙后侧，避开木箱和移动障碍物，返回起点。",
    ],
}

GENERIC_INSTRUCTION_TEMPLATES: List[str] = [
    "Follow the active subgoal cues safely toward the target destination while avoiding walls, crates, and moving obstacles.",
    "Navigate smoothly through the open corridors to the assigned goal, taking safe detours around unexpected obstacles and patrolling AGVs.",
    "按照当前语义路标指引安全前往目标点，主动避开墙壁、临时箱子和移动小车。",
    "沿畅通走廊平滑驶向目标位置，并在遇障时安全绕行。",
]


def _sample_instruction(rng: np.random.Generator, scene_name: str, route_type: str) -> str:
    if route_type == "reverse":
        pool = REVERSE_INSTRUCTION_TEMPLATES.get(scene_name, GENERIC_INSTRUCTION_TEMPLATES)
        return str(pool[int(rng.integers(0, len(pool)))])
    if route_type == "random":
        return str(GENERIC_INSTRUCTION_TEMPLATES[int(rng.integers(0, len(GENERIC_INSTRUCTION_TEMPLATES)))])
    pool = INSTRUCTION_TEMPLATES.get(scene_name, [default_instruction_for_scene(scene_name)])
    return str(pool[int(rng.integers(0, len(pool)))])


def _build_episode_subgoal_tracker(
    scene_id: str,
    route_type: str,
    instruction: str,
    goal: Tuple[float, float],
    base_astar: np.ndarray,
) -> VLAPlanner:
    """Create the exact semantic subgoal tracker matching closed-loop Route A inference."""
    if route_type == "forward":
        tracker = VLAPlanner(cfg=VLAConfig(backend="mock"), scene_name=scene_id, goal_xy=goal)
        tracker.reset_mission(instruction)
        return tracker
    if route_type == "reverse":
        return VLAPlanner(
            cfg=VLAConfig(backend="mock"),
            scene_name=scene_id,
            goal_xy=goal,
            custom_landmarks=build_reverse_landmarks(scene_id, goal),
        )

    # Random route: coarse static-corridor checkpoints spaced every 3.8 m (no dense A* trajectory leak)
    lms: List[SemanticLandmark] = []
    if len(base_astar) >= 2:
        start_xy = base_astar[0]
        goal_xy = np.asarray(goal, dtype=np.float64)
        diffs = np.linalg.norm(np.diff(base_astar, axis=0), axis=1)
        s_cum = np.concatenate([[0.0], np.cumsum(diffs)])
        total_s = float(s_cum[-1])
        s_pos = 3.8
        while s_pos < total_s - 0.5:
            px = float(np.interp(s_pos, s_cum, base_astar[:, 0]))
            py = float(np.interp(s_pos, s_cum, base_astar[:, 1]))
            pt = np.array([px, py], dtype=np.float64)
            if (
                float(np.linalg.norm(pt - start_xy)) > 1.2
                and float(np.linalg.norm(pt - goal_xy)) > 1.2
            ):
                lms.append(
                    SemanticLandmark(
                        name="corridor_waypoint",
                        xy=(px, py),
                        keywords=("corridor",),
                        capture_radius=0.95,
                        description="Intermediate corridor checkpoint along route",
                    )
                )
            s_pos += 3.8
    lms.append(
        SemanticLandmark(
            name="final_goal",
            xy=goal,
            keywords=("goal",),
            capture_radius=0.55,
            description="Final navigation goal",
        )
    )
    return VLAPlanner(
        cfg=VLAConfig(backend="mock"),
        scene_name=scene_id,
        goal_xy=goal,
        custom_landmarks=lms,
    )


def _load_scene_bundle(
    scene_name: str,
    ply_path: Optional[str] = None,
    align_ground: bool = False,
    voxel_size: Optional[float] = None,
    renderer_backend: str = "auto",
) -> Tuple[str, GaussianScene, ObstacleEllipses2D, np.ndarray, np.ndarray, np.ndarray, Tuple[float, float, float, float], Tuple[float, float], Tuple[float, float]]:
    rover_cfg = RoverConfig()
    if ply_path:
        scene = load_3dgs_ply(
            ply_path,
            max_gaussians=None if renderer_backend == "gsplat" else 60000,
            voxel_size=voxel_size,
            auto_align_ground=align_ground,
        )
        bounds = estimate_navigable_bounds(scene, z_min=0.05, z_max=1.25, min_opacity=0.25, margin=0.4)
        start = (float(bounds[0] + 0.9), float(bounds[2] + 0.9))
        goal = (float(bounds[1] - 0.9), float(bounds[3] - 0.9))
        sid = Path(ply_path).stem
    elif scene_name == "warehouse":
        scene = create_warehouse_3dgs_scene(seed=42)
        bounds = (0.0, 14.0, 0.0, 10.0)
        start = (1.2, 1.4)
        goal = (12.6, 8.6)
        sid = "warehouse"
    elif scene_name == "courtyard":
        scene = create_demo_3dgs_scene(seed=42)
        bounds = (0.0, 12.0, 0.0, 10.0)
        start = (1.0, 1.2)
        goal = (10.8, 8.6)
        sid = "courtyard"
    else:
        raise ValueError(f"Unknown scene: {scene_name}")

    obs_2d = project_to_2d_obstacles(scene, z_min=0.05, z_max=1.25, min_opacity=0.25, n_sigma=2.0)
    occ, xs, ys = rasterize_occupancy_grid(obs_2d, bounds=bounds, resolution=0.10, robot_radius=rover_cfg.radius)
    return sid, scene, obs_2d, occ, xs, ys, bounds, start, goal


def _sample_start_goal(
    rng: np.random.Generator,
    ep_idx: int,
    canon_start: Tuple[float, float],
    canon_goal: Tuple[float, float],
    obstacles_2d: ObstacleEllipses2D,
    occ_grid: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    robot_radius: float,
) -> Tuple[Tuple[float, float], Tuple[float, float], str]:
    """Focus ~67% on canonical forward route, ~17% reverse, ~17% random navigable pairs."""
    slot = ep_idx % 6
    if slot in (0, 1, 2, 3):
        return canon_start, canon_goal, "forward"
    if slot == 4:
        return canon_goal, canon_start, "reverse"

    free_r, free_c = np.where(~occ_grid)
    if len(free_r) < 10:
        return canon_start, canon_goal, "forward"

    for _ in range(40):
        i0 = int(rng.integers(0, len(free_r)))
        i1 = int(rng.integers(0, len(free_r)))
        p0 = (float(xs[free_c[i0]]), float(ys[free_r[i0]]))
        p1 = (float(xs[free_c[i1]]), float(ys[free_r[i1]]))
        if float(np.hypot(p1[0] - p0[0], p1[1] - p0[1])) < 4.5:
            continue
        c0, _, _ = obstacles_2d.query_clearance_and_grad(np.array(p0), robot_radius=robot_radius)
        c1, _, _ = obstacles_2d.query_clearance_and_grad(np.array(p1), robot_radius=robot_radius)
        if c0 < 0.30 or c1 < 0.30:
            continue
        try:
            path = plan_astar(p0, p1, occ_grid, xs, ys)
            arc = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
            if arc >= 4.8:
                return p0, p1, "random"
        except Exception:
            continue
    return canon_start, canon_goal, "forward"


def extract_future_arc_waypoints(
    traj_xy: np.ndarray,
    start_idx: int,
    pose_now: np.ndarray,
    offsets_m: Tuple[float, ...] = (0.55, 1.10, 1.65, 2.20),
) -> np.ndarray:
    """Sample `len(offsets_m)` future waypoints along `traj_xy[start_idx:]` in rover ego frame."""
    seg = np.asarray(traj_xy[start_idx:], dtype=np.float64)
    if len(seg) < 2:
        pts_w = np.repeat(np.asarray(pose_now[:2], dtype=np.float64)[None, :], len(offsets_m), axis=0)
    else:
        diffs = np.linalg.norm(np.diff(seg, axis=0), axis=1)
        s_cum = np.concatenate([[0.0], np.cumsum(diffs)])
        total_s = float(s_cum[-1])
        pts_w = np.empty((len(offsets_m), 2), dtype=np.float64)
        for i, off in enumerate(offsets_m):
            s_q = min(off, total_s)
            pts_w[i, 0] = float(np.interp(s_q, s_cum, seg[:, 0]))
            pts_w[i, 1] = float(np.interp(s_q, s_cum, seg[:, 1]))

    ego = world_to_ego_waypoints(pose_now, pts_w)
    ego[:, 0] = np.clip(ego[:, 0], -0.25, 2.40)
    ego[:, 1] = np.clip(ego[:, 1], -1.40, 1.40)
    return ego


def label_semantic_action(
    wps_ego: np.ndarray,
    v_act: float,
    rem_dist_m: float,
    cbf_intervened: bool = False,
    near_hazard: bool = False,
) -> Tuple[str, float, str]:
    """Derive discrete `semantic_action`, `target_speed`, and concise reasoning from expert kinematics."""
    if rem_dist_m < 0.45 and abs(v_act) < 0.25:
        return "STOP", 0.0, "Arrived at destination; command stop."
    if cbf_intervened and near_hazard and abs(v_act) < 0.10 and rem_dist_m > 0.65:
        return "YIELD", 0.35, "Yielding briefly while CBF-QP clears nearby hazard."

    end_x = max(float(wps_ego[-1, 0]), 0.15)
    end_y = float(wps_ego[-1, 1])
    ang = float(np.arctan2(end_y, end_x))
    tgt_speed = float(np.clip(max(v_act, 0.52), 0.45, 1.08))
    if rem_dist_m < 1.2:
        tgt_speed = min(tgt_speed, max(0.30, 0.65 * rem_dist_m))

    if (cbf_intervened or near_hazard) and abs(end_y) > 0.14:
        if end_y >= 0.0:
            return "DETOUR_LEFT", round(tgt_speed, 2), "Detour left smoothly to keep clearance from nearby obstacle."
        return "DETOUR_RIGHT", round(tgt_speed, 2), "Detour right smoothly to keep clearance from nearby obstacle."
    if ang > 0.26:
        return "TURN_LEFT", round(tgt_speed, 2), f"Follow left curve ({np.degrees(ang):+.0f} deg) along open corridor."
    if ang < -0.26:
        return "TURN_RIGHT", round(tgt_speed, 2), f"Follow right curve ({np.degrees(ang):+.0f} deg) along open corridor."
    return "MOVE_FORWARD", round(tgt_speed, 2), "Corridor ahead is clear; continue forward smoothly."


def _save_sample_record(
    img_dir: Path,
    sample_id: str,
    episode_id: int,
    source: str,
    scene_id: str,
    instruction: str,
    pose: np.ndarray,
    goal: Tuple[float, float],
    t_s: float,
    v_act: float,
    rgb_uint8: np.ndarray,
    depth_frame: np.ndarray,
    hit_alpha: np.ndarray,
    wps_ego: np.ndarray,
    sem_act: str,
    tgt_speed: float,
    reasoning: str,
    cbf_flag: bool,
    subgoal_desc: Optional[str] = None,
    history_desc: Optional[str] = None,
    jpeg_quality: int = 88,
) -> dict:
    img_rel = f"images/{sample_id}.jpg"
    img_path = img_dir / f"{sample_id}.jpg"
    Image.fromarray(np.asarray(rgb_uint8, dtype=np.uint8), mode="RGB").save(
        img_path, format="JPEG", quality=jpeg_quality
    )

    depth_sum = summarize_depth_sectors(depth_frame, hit_alpha)
    sys_p, usr_p = build_vla_prompts(
        instruction=instruction,
        pose_xyyaw=pose,
        v_act=v_act,
        goal_xy=goal,
        subgoal_desc=subgoal_desc,
        depth_summary=depth_sum,
        num_waypoints=len(wps_ego),
        history_desc=history_desc,
    )
    task_done = (sem_act == "STOP")
    assistant_obj = {
        "semantic_action": sem_act,
        "waypoints_ego": np.round(wps_ego, 3).tolist(),
        "target_speed": round(float(tgt_speed), 2),
        "task_complete": task_done,
        "reasoning": reasoning,
    }
    assistant_str = json.dumps(assistant_obj, ensure_ascii=False)

    # Self-verify generated label through the exact runtime JSON parser
    parsed = parse_vla_json_response(assistant_str, pose, VLAConfig(num_waypoints=len(wps_ego)))
    assert parsed.parse_ok, f"Internal label serialization failed for {sample_id}"

    return {
        "id": sample_id,
        "episode_id": episode_id,
        "source": source,
        "scene": scene_id,
        "image": img_rel,
        "system": sys_p,
        "user": usr_p,
        "assistant": assistant_str,
        "meta": {
            "t": round(float(t_s), 2),
            "pose": [round(float(v), 3) for v in pose],
            "goal": [round(float(goal[0]), 3), round(float(goal[1]), 3)],
            "semantic_action": sem_act,
            "cbf_intervened": bool(cbf_flag),
            "subgoal_desc": subgoal_desc,
            "history_desc": history_desc,
        },
    }


def _make_dyn_manager(scene_id: str, enable: bool):
    if not enable:
        return None
    if scene_id == "warehouse":
        return create_warehouse_moving_obstacles()
    if scene_id == "courtyard":
        return create_courtyard_moving_obstacles()
    return None


def _write_jsonl(path: Path, records: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _compute_dataset_stats(records: List[dict]) -> dict:
    counts: Dict[str, int] = {}
    scenes: Dict[str, int] = {}
    sources: Dict[str, int] = {}
    for r in records:
        sa = r.get("meta", {}).get("semantic_action", "UNKNOWN")
        counts[sa] = counts.get(sa, 0) + 1
        sc = r.get("scene", "unknown")
        scenes[sc] = scenes.get(sc, 0) + 1
        src = r.get("source", "unknown")
        sources[src] = sources.get(src, 0) + 1
    return {
        "total_samples": len(records),
        "action_distribution": counts,
        "scene_distribution": scenes,
        "source_distribution": sources,
    }


def collect_expert_dataset(
    out_dir: Path,
    scenes: List[str],
    num_episodes: int = 4,
    ply_path: Optional[str] = None,
    align_ground: bool = False,
    voxel_size: Optional[float] = None,
    renderer_backend: str = "auto",
    img_width: int = 384,
    img_height: int = 288,
    sample_stride: int = 5,
    dynamic_obstacles: bool = True,
    max_unmapped: int = 2,
    val_ratio: float = 0.15,
    seed: int = 2026,
) -> Tuple[Path, Path, dict]:
    """Collect collision-free expert `(RGB + Prompt -> Ego Waypoints JSON)` demonstrations."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rover_cfg = RoverConfig()
    dt = 0.04
    cam_cfg = CameraConfig(width=img_width, height=img_height)

    # Cache loaded static scene bundles so multi-episode collection stays snappy
    bundle_cache = {}
    scene_list = [ply_path] if ply_path else scenes
    for s_key in scene_list:
        if ply_path:
            bundle_cache[s_key] = _load_scene_bundle(
                "custom", ply_path=ply_path, align_ground=align_ground, voxel_size=voxel_size, renderer_backend=renderer_backend
            )
        else:
            bundle_cache[s_key] = _load_scene_bundle(s_key, renderer_backend=renderer_backend)

    all_episode_records: List[Tuple[int, List[dict]]] = []
    scene_accepted_counts: Dict[str, int] = {s_key: 0 for s_key in scene_list}
    accepted_eps = 0
    attempt_eps = 0
    max_attempts = max(num_episodes * 3, num_episodes + 4)
    t_all0 = time.perf_counter()

    while accepted_eps < num_episodes and attempt_eps < max_attempts:
        min_cnt = min(scene_accepted_counts.values())
        s_key = next(s for s in scene_list if scene_accepted_counts[s] == min_cnt)
        ep_seed = seed + attempt_eps * 17
        attempt_eps += 1

        scene_id, base_scene, obs_2d, occ_base, xs, ys, bounds, c_start, c_goal = bundle_cache[s_key]
        dyn_manager = _make_dyn_manager(scene_id, enable=dynamic_obstacles)
        dyn_phase = float(rng.uniform(0.0, 12.0))

        start, goal, route_type = _sample_start_goal(
            rng, scene_accepted_counts[s_key], c_start, c_goal, obs_2d, occ_base, xs, ys, rover_cfg.radius
        )

        # Build base plan to place optional unmapped crates along open corridor stretches
        try:
            base_astar = plan_astar(start, goal, occ_base, xs, ys)
        except Exception:
            continue

        unmap_n = int(rng.integers(0, max_unmapped + 1)) if max_unmapped > 0 else 0
        extra_scene, extra_obs = None, None
        if unmap_n > 0:
            extra_scene, extra_obs = build_unmapped_obstacles_along_path(
                base_astar[:, 0], base_astar[:, 1], obs_2d, rover_cfg.radius,
                count=unmap_n, seed=ep_seed, dyn_manager=dyn_manager,
            )

        true_obs = merge_obstacles(obs_2d, extra_obs)
        render_scene = merge_scenes(base_scene, extra_scene)
        occ_true, _, _ = rasterize_occupancy_grid(true_obs, bounds=bounds, resolution=0.10, robot_radius=rover_cfg.radius)

        try:
            astar_path = plan_astar(start, goal, occ_true, xs, ys)
            pruned = shortcut_path(
                astar_path, true_obs, robot_radius=rover_cfg.radius, safety_margin=0.16,
                occ_grid=occ_true, xs=xs, ys=ys,
            )
            ref_traj = smooth_and_parameterize(pruned, dt=dt, v_max=1.10, a_max=0.95, a_lat_max=0.85)
        except Exception:
            continue

        xy_jit = 0.18 if route_type in ("forward", "reverse") else 0.12
        yaw_jit = 0.35 if route_type in ("forward", "reverse") else 0.25
        init_yaw = float(ref_traj.theta[0]) + float(rng.uniform(-yaw_jit, yaw_jit))
        init_state = np.array(
            [
                start[0] + float(rng.uniform(-xy_jit, xy_jit)),
                start[1] + float(rng.uniform(-xy_jit, xy_jit)),
                init_yaw,
            ],
            dtype=np.float64,
        )
        c_init, _, _ = true_obs.query_clearance_and_grad(init_state[:2], robot_radius=rover_cfg.radius)
        if c_init < 0.12:
            init_state = np.array([start[0], start[1], float(ref_traj.theta[0])], dtype=np.float64)

        rover = DiffDriveRover(init_state, rover_cfg)
        mppi = GPU_MPPIController(
            rover_cfg, true_obs, bounds=bounds,
            cfg=MPPIConfig(static_soft_margin=0.24, static_hard_margin=0.06),
        )
        cbf = GaussianCBFSafetyFilter(rover_cfg)

        max_steps = len(ref_traj.t) + 220
        states: List[np.ndarray] = []
        vs: List[float] = []
        ws: List[float] = []
        cbf_flags: List[bool] = []
        near_hazards: List[bool] = []
        u_prev = (0.0, 0.0)
        progress_idx = 0
        col_steps = 0

        # Fast rollout phase (NO rendering yet — skip failed attempts in milliseconds!)
        for k in range(max_steps):
            t_cur = k * dt
            t_dyn = t_cur + dyn_phase
            dyn_obs = dyn_manager.states_at(t_dyn) if dyn_manager is not None else None

            states.append(rover.state.copy())
            vs.append(float(rover.v_act))
            ws.append(float(rover.omega_act))

            win_lo = max(0, progress_idx - 10)
            win_hi = min(len(ref_traj.t), progress_idx + 40)
            dists_w = np.hypot(ref_traj.x[win_lo:win_hi] - rover.state[0], ref_traj.y[win_lo:win_hi] - rover.state[1])
            nearest_idx = win_lo + int(np.argmin(dists_w))
            progress_idx = max(progress_idx, nearest_idx)
            target_idx = min(max(k, nearest_idx), min(nearest_idx + 12, len(ref_traj.t) - 1))

            u_nom = mppi.compute_control(
                rover.state, rover.v_act, rover.omega_act, ref_traj, target_idx, dyn_obs=dyn_obs, u_prev=u_prev
            )
            v_s, w_s, intervened, min_clr_k = cbf.filter(
                rover.state, u_nom, true_obs, u_prev=u_prev, dyn_obs=dyn_obs
            )
            v_s, w_s = apply_rate_and_grip_limits(
                (v_s, w_s), u_prev, dt, rover_cfg, emergency=(intervened and min_clr_k < 0.08)
            )
            u_prev = (v_s, w_s)
            cbf_flags.append(intervened)

            true_clr, _, _ = true_obs.query_clearance_and_grad(rover.state[:2], robot_radius=rover_cfg.radius, search_margin=0.8)
            haz = False
            if dyn_obs is not None and len(dyn_obs[0]) > 0:
                d_c, _, d_r = dyn_obs
                d_min = float(np.min(np.hypot(d_c[:, 0] - rover.state[0], d_c[:, 1] - rover.state[1]) - (rover_cfg.radius + d_r)))
                true_clr = min(true_clr, d_min)
                if d_min < 1.25:
                    haz = True
            if extra_obs is not None and len(extra_obs.centers) > 0:
                e_clr, _, _ = extra_obs.query_clearance_and_grad(rover.state[:2], robot_radius=rover_cfg.radius, search_margin=1.5)
                if e_clr < 1.15:
                    haz = True
            near_hazards.append(haz)
            if true_clr < 0.0:
                col_steps += 1

            rover.step(v_s, w_s, dt)
            d_goal = float(np.hypot(rover.state[0] - goal[0], rover.state[1] - goal[1]))
            if target_idx == len(ref_traj.t) - 1 and d_goal < 0.35 and abs(rover.v_act) < 0.16:
                break

        final_err = float(np.hypot(rover.state[0] - goal[0], rover.state[1] - goal[1]))
        if col_steps > 0 or final_err > 0.40 or len(states) < 20:
            print(f"[Expert Skip] ep_attempt={attempt_eps} scene={scene_id} col={col_steps} goal_err={final_err:.3f}m")
            continue

        # Select keyframes: regular stride + sharp turns + hazard/CBF events + final arrival
        states_arr = np.asarray(states, dtype=np.float64)
        sample_indices: List[int] = []
        for k in range(len(states_arr)):
            is_regular = (k % sample_stride == 0)
            is_sharp = (abs(ws[k]) > 0.65 and (not sample_indices or k - sample_indices[-1] >= 3))
            is_event = ((cbf_flags[k] or near_hazards[k]) and (not sample_indices or k - sample_indices[-1] >= 3))
            is_end = (k == len(states_arr) - 1)
            if is_regular or is_sharp or is_event or is_end:
                sample_indices.append(k)

        # Single-pass rendering ONLY for accepted keyframes
        renderer = GSplatRenderer(render_scene, cam_cfg=cam_cfg, backend=renderer_backend)
        instruction = _sample_instruction(rng, scene_id, route_type)
        lm_tracker = _build_episode_subgoal_tracker(scene_id, route_type, instruction, goal, base_astar)
        active_lms = [lm_tracker._advance_subgoal(states_arr[t]) for t in range(len(states_arr))]
        slow_stride_k = max(4, int(round(VLAConfig().slow_period_s / dt)))
        ep_records: List[dict] = []
        for k in sample_indices:
            t_cur = k * dt
            if dyn_manager is not None:
                renderer.set_dynamic_gaussians(*dyn_manager.gaussian_splats_at(t_cur + dyn_phase))
            rgb_f, depth_f, alpha_f = renderer.render_numpy(states_arr[k], use_median_depth=False)
            rgb_u8 = np.clip(rgb_f * 255.0, 0.0, 255.0).astype(np.uint8)

            # Reconstruct exact 1..3 preceding slow ticks for short-horizon motion memory
            hist_steps: List[HistoryStep] = []
            for mult in (3, 2, 1):
                kp = k - mult * slow_stride_k
                if kp >= 0:
                    wps_kp = extract_future_arc_waypoints(states_arr[:, :2], kp, states_arr[kp])
                    rem_kp = float(np.hypot(goal[0] - states_arr[kp, 0], goal[1] - states_arr[kp, 1]))
                    sa_kp, spd_kp, _ = label_semantic_action(
                        wps_kp, vs[kp], rem_kp, cbf_intervened=cbf_flags[kp], near_hazard=near_hazards[kp]
                    )
                    hist_steps.append(
                        HistoryStep(
                            pose_xyyaw=states_arr[kp],
                            semantic_action=sa_kp,
                            target_speed=spd_kp,
                            wp_end_ego=wps_kp[-1],
                        )
                    )
            hist_desc = format_motion_history(hist_steps, states_arr[k], max_steps=3)

            wps_ego = extract_future_arc_waypoints(states_arr[:, :2], k, states_arr[k])
            rem_dist = float(np.hypot(goal[0] - states_arr[k, 0], goal[1] - states_arr[k, 1]))
            sem_act, tgt_spd, reason = label_semantic_action(
                wps_ego, vs[k], rem_dist, cbf_intervened=cbf_flags[k], near_hazard=near_hazards[k]
            )
            sg_desc = format_subgoal_desc(states_arr[k], active_lms[k])
            sid = f"ep{accepted_eps:04d}_k{k:04d}"
            rec = _save_sample_record(
                img_dir=img_dir,
                sample_id=sid,
                episode_id=accepted_eps,
                source="expert",
                scene_id=scene_id,
                instruction=instruction,
                pose=states_arr[k],
                goal=goal,
                t_s=t_cur,
                v_act=vs[k],
                rgb_uint8=rgb_u8,
                depth_frame=depth_f,
                hit_alpha=alpha_f,
                wps_ego=wps_ego,
                sem_act=sem_act,
                tgt_speed=tgt_spd,
                reasoning=reason,
                cbf_flag=cbf_flags[k],
                subgoal_desc=sg_desc,
                history_desc=hist_desc,
            )
            ep_records.append(rec)

        all_episode_records.append((accepted_eps, ep_records))
        scene_accepted_counts[s_key] += 1
        accepted_eps += 1
        print(
            f"[Expert EP {accepted_eps}/{num_episodes}] scene={scene_id} unmap={unmap_n} route={route_type} | "
            f"steps={len(states_arr)} keyframes={len(ep_records)} goal_err={final_err:.3f}m | backend={renderer.backend}"
        )

    # Episode-disjoint train/val split
    n_eps = len(all_episode_records)
    if n_eps == 0:
        raise RuntimeError("No valid expert episodes passed quality gate.")
    n_val = 1 if n_eps >= 2 and int(round(n_eps * val_ratio)) < 1 else int(round(n_eps * val_ratio))
    n_val = min(n_val, max(n_eps - 1, 0))

    val_eps = set(range(n_eps - n_val, n_eps))
    train_recs: List[dict] = []
    val_recs: List[dict] = []
    for ep_id, recs in all_episode_records:
        if ep_id in val_eps:
            val_recs.extend(recs)
        else:
            train_recs.extend(recs)

    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    _write_jsonl(train_path, train_recs)
    _write_jsonl(val_path, val_recs)

    stats = {
        "mode": "expert",
        "elapsed_s": round(time.perf_counter() - t_all0, 2),
        "accepted_episodes": n_eps,
        "train_episodes": n_eps - len(val_eps),
        "val_episodes": len(val_eps),
        "train": _compute_dataset_stats(train_recs),
        "val": _compute_dataset_stats(val_recs),
    }
    stats_path = out_dir / "dataset_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[Expert Done] {len(train_recs)} train + {len(val_recs)} val samples "
        f"({stats['elapsed_s']:.1f}s) -> {out_dir.resolve()}"
    )
    return train_path, val_path, stats


def collect_dagger_dataset(
    out_dir: Path,
    scenes: List[str],
    num_episodes: int = 2,
    dagger_round: int = 1,
    vla_cfg: Optional[VLAConfig] = None,
    renderer_backend: str = "auto",
    img_width: int = 384,
    img_height: int = 288,
    dynamic_obstacles: bool = True,
    max_unmapped: int = 1,
    sim_latency_s: float = 0.64,
    oversample_dagger: int = 2,
    seed: int = 4090,
) -> Tuple[Path, Optional[Path], dict]:
    """Run student VLA closed-loop under CBF-QP shield and label deviations with online A* expert."""
    rng = np.random.default_rng(seed + dagger_round * 101)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rover_cfg = RoverConfig()
    dt = 0.04
    cam_cfg = CameraConfig(width=img_width, height=img_height)
    base_vcfg = vla_cfg if vla_cfg is not None else VLAConfig(backend="mock", mock_noise_std=0.18, mock_hallucination_prob=0.25)
    shared_vla = VLAPlanner(cfg=base_vcfg) if base_vcfg.backend == "local_hf" else None
    if shared_vla is not None:
        shared_vla.warmup()

    dagger_records: List[dict] = []
    t0 = time.perf_counter()

    for ep in range(num_episodes):
        s_name = scenes[ep % len(scenes)]
        scene_id, base_scene, obs_2d, occ_base, xs, ys, bounds, start, goal = _load_scene_bundle(
            s_name, renderer_backend=renderer_backend
        )
        dyn_manager = _make_dyn_manager(scene_id, enable=dynamic_obstacles)
        dyn_phase = float(rng.uniform(0.0, 10.0))

        # Reference expert corridor + realistic unmapped crates matching MC evaluation
        base_astar = plan_astar(start, goal, occ_base, xs, ys)
        unmap_n = int(rng.integers(0, max_unmapped + 1)) if max_unmapped > 0 else 0
        extra_scene, extra_obs = None, None
        if unmap_n > 0:
            extra_scene, extra_obs = build_unmapped_obstacles_along_path(
                base_astar[:, 0], base_astar[:, 1], obs_2d, rover_cfg.radius,
                count=unmap_n, seed=seed + ep * 37 + dagger_round * 101, dyn_manager=dyn_manager,
            )
        true_obs = merge_obstacles(obs_2d, extra_obs)
        render_scene = merge_scenes(base_scene, extra_scene)
        occ_true, _, _ = rasterize_occupancy_grid(true_obs, bounds=bounds, resolution=0.10, robot_radius=rover_cfg.radius)
        try:
            global_astar = plan_astar(start, goal, occ_true, xs, ys)
        except Exception:
            global_astar = base_astar

        renderer = GSplatRenderer(render_scene, cam_cfg=cam_cfg, backend=renderer_backend)
        init_yaw = 1.15 if scene_id == "warehouse" else 0.70
        init_state = np.array(
            [
                start[0] + float(rng.uniform(-0.15, 0.15)),
                start[1] + float(rng.uniform(-0.15, 0.15)),
                init_yaw + float(rng.uniform(-0.25, 0.25)),
            ],
            dtype=np.float64,
        )
        c_init, _, _ = true_obs.query_clearance_and_grad(init_state[:2], robot_radius=rover_cfg.radius)
        if c_init < 0.12:
            init_state = np.array([start[0], start[1], init_yaw], dtype=np.float64)
        rover = DiffDriveRover(init_state, rover_cfg)

        ep_vcfg = VLAConfig(
            backend=base_vcfg.backend,
            api_url=base_vcfg.api_url,
            api_key=base_vcfg.api_key,
            model_name=base_vcfg.model_name,
            lora_path=base_vcfg.lora_path,
            slow_period_s=base_vcfg.slow_period_s,
            mock_noise_std=base_vcfg.mock_noise_std,
            mock_hallucination_prob=base_vcfg.mock_hallucination_prob,
            mock_seed=seed + ep + dagger_round * 31,
        )
        if shared_vla is not None:
            vla = shared_vla
            vla.scene_name = scene_id
            vla.goal_xy = goal
        else:
            vla = VLAPlanner(cfg=ep_vcfg, scene_name=scene_id, goal_xy=goal)
        instruction = _sample_instruction(rng, scene_id, "forward")
        vla.reset_mission(instruction)

        acfg = AsyncRuntimeConfig(
            mode="sim_delayed" if sim_latency_s > 1e-4 else "sync",
            slow_period_s=ep_vcfg.slow_period_s,
            sim_latency_s=float(max(0.0, sim_latency_s)),
            seed=seed + ep,
        )
        async_planner = AsyncSlowPlanner(vla, cfg=acfg)
        mppi = GPU_MPPIController(
            rover_cfg, true_obs, bounds=bounds,
            cfg=MPPIConfig(w_pos=11.0, w_terminal=3.5, static_soft_margin=0.20, static_hard_margin=0.06),
        )
        cbf = GaussianCBFSafetyFilter(rover_cfg)

        local_traj: Optional[ReferenceTrajectory] = None
        local_start_k = 0
        max_steps = 1250
        u_prev = (0.0, 0.0)
        last_label_k = -100
        last_labeled_xy: Optional[np.ndarray] = None
        same_spot_count = 0
        ep_dagger = 0
        col_steps = 0
        dummy_u8 = np.zeros((1, 1, 3), dtype=np.uint8)

        try:
            for k in range(max_steps):
                t_cur = k * dt
                dyn_obs = dyn_manager.states_at(t_cur + dyn_phase) if dyn_manager is not None else None
                if dyn_manager is not None:
                    renderer.set_dynamic_gaussians(*dyn_manager.gaussian_splats_at(t_cur + dyn_phase))

                # Capture pre-decision motion history so DAgger prompt matches inference 1-to-1
                hist_desc_before = vla.format_current_history(rover.state)
                will_submit = async_planner.needs_vlm_frame(t_cur)
                rgb_f = depth_f = alpha_f = None
                if will_submit:
                    rgb_f, depth_f, alpha_f = renderer.render_numpy(rover.state, use_median_depth=False)
                    rgb_u8 = np.clip(rgb_f * 255.0, 0.0, 255.0).astype(np.uint8)
                else:
                    rgb_u8 = dummy_u8

                frame = SensorFrame(
                    timestamp_s=t_cur,
                    pose_belief=rover.state.copy(),
                    v_act=rover.v_act,
                    omega_act=rover.omega_act,
                    rgb_uint8=rgb_u8,
                    depth_frame=depth_f,
                    hit_alpha=alpha_f,
                )
                new_act, _, is_new_plan = async_planner.step(frame, instruction)
                if is_new_plan and new_act is not None:
                    local_traj = vla_action_to_local_trajectory(rover.state, rover.v_act, new_act, dt=dt)
                    local_start_k = k

                if local_traj is None:
                    # Wait briefly until initial delayed action arrives
                    u_nom = (0.0, 0.0)
                else:
                    idx_loc = min(k - local_start_k, len(local_traj.t) - 1)
                    u_nom = mppi.compute_control(
                        rover.state, rover.v_act, rover.omega_act, local_traj, idx_loc, dyn_obs=dyn_obs, u_prev=u_prev
                    )
                v_s, w_s, intervened, min_clr_k = cbf.filter(
                    rover.state, u_nom, true_obs, u_prev=u_prev, dyn_obs=dyn_obs
                )
                v_s, w_s = apply_rate_and_grip_limits(
                    (v_s, w_s), u_prev, dt, rover_cfg, emergency=(intervened and min_clr_k < 0.08)
                )
                u_prev = (v_s, w_s)

                true_clr, _, _ = true_obs.query_clearance_and_grad(rover.state[:2], robot_radius=rover_cfg.radius)
                if true_clr < 0.0:
                    col_steps += 1

                dev_m = float(np.min(np.linalg.norm(global_astar - rover.state[:2], axis=1)))
                is_stalled_hist = ("STALLED" in hist_desc_before)
                should_label = will_submit or ((intervened or dev_m > 0.30 or is_stalled_hist) and (k - last_label_k) >= 6)
                if should_label:
                    # Prevent flooding the dataset with dozens of duplicate frames at one stuck coordinate
                    if last_labeled_xy is not None and float(np.linalg.norm(rover.state[:2] - last_labeled_xy)) < 0.15:
                        same_spot_count += 1
                    else:
                        same_spot_count = 0
                    if same_spot_count < 3:
                        try:
                            corr_astar = plan_astar((float(rover.state[0]), float(rover.state[1])), goal, occ_true, xs, ys)
                            corr_pruned = shortcut_path(
                                corr_astar, true_obs, robot_radius=rover_cfg.radius, safety_margin=0.16,
                                occ_grid=occ_true, xs=xs, ys=ys,
                            )
                            corr_traj = smooth_and_parameterize(
                                corr_pruned, dt=dt, v_max=1.05, a_max=0.95, a_lat_max=0.85,
                                v_start=max(0.25, rover.v_act), init_heading=float(rover.state[2]),
                            )
                            if rgb_f is None:
                                rgb_f, depth_f, alpha_f = renderer.render_numpy(rover.state, use_median_depth=False)
                            rgb_u8_lbl = np.clip(rgb_f * 255.0, 0.0, 255.0).astype(np.uint8)
                            corr_xy = np.column_stack([corr_traj.x, corr_traj.y])
                            wps_ego = extract_future_arc_waypoints(corr_xy, 0, rover.state)
                            rem_dist = float(np.hypot(goal[0] - rover.state[0], goal[1] - rover.state[1]))
                            sem_act, tgt_spd, reason = label_semantic_action(
                                wps_ego, max(rover.v_act, 0.52), rem_dist,
                                cbf_intervened=intervened, near_hazard=(dev_m > 0.30 or intervened or is_stalled_hist),
                            )
                            if is_stalled_hist:
                                reason = "DAgger stall-escape: " + reason
                            elif intervened or dev_m > 0.30:
                                reason = f"DAgger recovery (dev={dev_m:.2f}m): " + reason
                            active_lm = vla._advance_subgoal(rover.state)
                            sg_desc = format_subgoal_desc(rover.state, active_lm)
                            sid = f"dagger_r{dagger_round}_ep{ep:03d}_k{k:04d}"
                            rec = _save_sample_record(
                                img_dir=img_dir,
                                sample_id=sid,
                                episode_id=10000 * dagger_round + ep,
                                source=f"dagger_r{dagger_round}",
                                scene_id=scene_id,
                                instruction=instruction,
                                pose=rover.state,
                                goal=goal,
                                t_s=t_cur,
                                v_act=rover.v_act,
                                rgb_uint8=rgb_u8_lbl,
                                depth_frame=depth_f,
                                hit_alpha=alpha_f,
                                wps_ego=wps_ego,
                                sem_act=sem_act,
                                tgt_speed=tgt_spd,
                                reasoning=reason,
                                cbf_flag=intervened,
                                subgoal_desc=sg_desc,
                                history_desc=hist_desc_before,
                            )
                            dagger_records.append(rec)
                            last_label_k = k
                            last_labeled_xy = rover.state[:2].copy()
                            ep_dagger += 1
                        except Exception:
                            pass

                rover.step(v_s, w_s, dt)
                if float(np.hypot(rover.state[0] - goal[0], rover.state[1] - goal[1])) < 0.45:
                    break
        finally:
            async_planner.close()

        print(
            f"[DAgger R{dagger_round} EP {ep + 1}/{num_episodes}] scene={scene_id} unmap={unmap_n} "
            f"lat={sim_latency_s:.2f}s labeled={ep_dagger} col={col_steps}"
        )

    dagger_path = out_dir / f"dagger_round{dagger_round}.jsonl"
    _write_jsonl(dagger_path, dagger_records)

    merged_path: Optional[Path] = None
    base_train = out_dir / "train.jsonl"
    if base_train.exists():
        base_recs = [json.loads(line) for line in base_train.read_text(encoding="utf-8").splitlines() if line.strip()]
        merged_recs = list(base_recs) + dagger_records * max(1, oversample_dagger)
        merged_path = out_dir / f"train_dagger_r{dagger_round}.jsonl"
        _write_jsonl(merged_path, merged_recs)
        print(f"[DAgger Merge] {len(base_recs)} base + {len(dagger_records)}x{oversample_dagger} -> {merged_path.name} ({len(merged_recs)} total)")

    stats = {
        "mode": "dagger",
        "round": dagger_round,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "dagger_stats": _compute_dataset_stats(dagger_records),
    }
    return dagger_path, merged_path, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M4-3 Automated Expert & DAgger VLA Data Collector")
    parser.add_argument("--mode", choices=["expert", "dagger"], default="expert")
    parser.add_argument("--scenes", nargs="+", default=["warehouse", "courtyard"], choices=["warehouse", "courtyard"])
    parser.add_argument("--ply", type=str, default=None, help="Optional real 3DGS .ply scene")
    parser.add_argument("--align-ground", action="store_true")
    parser.add_argument("--voxel-size", type=float, default=None)
    parser.add_argument("--num-episodes", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=Path("data") / "vla_dataset")
    parser.add_argument("--renderer", type=str, default="auto", choices=["auto", "gsplat", "torch"])
    parser.add_argument("--img-width", type=int, default=384)
    parser.add_argument("--img-height", type=int, default=288)
    parser.add_argument("--sample-stride", type=int, default=5)
    parser.add_argument("--max-unmapped", type=int, default=2)
    parser.add_argument("--no-dynamic", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    # DAgger student options
    parser.add_argument("--dagger-round", type=int, default=1)
    parser.add_argument("--dagger-oversample", type=int, default=2)
    parser.add_argument("--sim-latency", type=float, default=0.64, help="Simulated slow latency during DAgger rollouts (s)")
    parser.add_argument("--vla-backend", type=str, default="mock", choices=["mock", "remote_api", "local_hf"])
    parser.add_argument("--vla-model", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--vla-url", type=str, default="http://127.0.0.1:8000/v1/chat/completions")
    parser.add_argument("--lora-path", type=str, default=None)
    parser.add_argument("--mock-noise", type=float, default=0.18)
    parser.add_argument("--mock-hallucination", type=float, default=0.25)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "expert":
        collect_expert_dataset(
            out_dir=args.out_dir,
            scenes=args.scenes,
            num_episodes=args.num_episodes,
            ply_path=args.ply,
            align_ground=args.align_ground,
            voxel_size=args.voxel_size,
            renderer_backend=args.renderer,
            img_width=args.img_width,
            img_height=args.img_height,
            sample_stride=args.sample_stride,
            dynamic_obstacles=not args.no_dynamic,
            max_unmapped=args.max_unmapped,
            seed=args.seed,
        )
    else:
        vcfg = VLAConfig(
            backend=args.vla_backend,
            api_url=args.vla_url,
            model_name=args.vla_model,
            lora_path=args.lora_path,
            mock_noise_std=args.mock_noise,
            mock_hallucination_prob=args.mock_hallucination,
        )
        collect_dagger_dataset(
            out_dir=args.out_dir,
            scenes=args.scenes,
            num_episodes=args.num_episodes,
            dagger_round=args.dagger_round,
            vla_cfg=vcfg,
            renderer_backend=args.renderer,
            img_width=args.img_width,
            img_height=args.img_height,
            dynamic_obstacles=not args.no_dynamic,
            max_unmapped=min(args.max_unmapped, 1),
            sim_latency_s=args.sim_latency,
            oversample_dagger=args.dagger_oversample,
            seed=args.seed,
        )
