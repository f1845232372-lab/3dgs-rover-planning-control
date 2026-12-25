"""Verification suite for V4 engineering foundation (M4-1 + M4-2)."""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

from async_vla_runtime import (
    AsyncRuntimeConfig,
    AsyncSlowPlanner,
    SensorFrame,
    WatchdogConfig,
    WatchdogStatus,
    reanchor_delayed_action,
)
from collect_expert_data import (
    collect_dagger_dataset,
    collect_expert_dataset,
    extract_future_arc_waypoints,
    label_semantic_action,
)
from controller import GaussianCBFSafetyFilter, RoverConfig
from gaussian_scene import (
    GaussianScene,
    ObstacleEllipses2D,
    align_scene_to_ground,
    calibrate_room_scale,
    create_warehouse_3dgs_scene,
    estimate_navigable_bounds,
    find_navigable_start_goal,
    load_3dgs_ply,
    project_to_2d_obstacles,
    quat_multiply,
    quats_to_rot_mats,
    rot_mat_to_quat,
    save_3dgs_ply,
    voxel_downsample_scene,
)
from gsplat_renderer import GSplatRenderer, has_gsplat
from renderer import CameraConfig
from vla_planner import (
    HistoryStep,
    VLAAction,
    VLAConfig,
    VLAPlanner,
    build_reverse_landmarks,
    build_vla_prompts,
    default_instruction_for_scene,
    ego_to_world_waypoints,
    format_motion_history,
    format_subgoal_desc,
    parse_vla_json_response,
    vla_action_to_local_trajectory,
    world_to_ego_waypoints,
)


def test_m4_1_ply_and_ground_alignment() -> None:
    print("\n--- [Test 1/4] M4-1 PLY Round-Trip + Tilted Ground Alignment ---")
    scene = create_warehouse_3dgs_scene(seed=42)

    # Apply a known 24-degree 3D tilt + arbitrary translation (simulating real COLMAP export)
    ax_rot = np.array([0.6, -0.8, 0.0], dtype=np.float64)
    ax_rot /= np.linalg.norm(ax_rot)
    ang = np.radians(24.0)
    K = np.array(
        [[0.0, -ax_rot[2], ax_rot[1]], [ax_rot[2], 0.0, -ax_rot[0]], [-ax_rot[1], ax_rot[0], 0.0]]
    )
    R_tilt = np.eye(3) + np.sin(ang) * K + (1.0 - np.cos(ang)) * (K @ K)
    q_tilt = rot_mat_to_quat(R_tilt)

    # Verify quaternion -> rotation matrix exactness
    R_rec = quats_to_rot_mats(q_tilt[None, :])[0]
    assert np.allclose(R_tilt, R_rec, atol=1e-6), "rot_mat_to_quat mismatch"

    offset = np.array([3.5, -2.2, 4.7], dtype=np.float64)
    tilted_scene = GaussianScene(
        means=scene.means @ R_tilt.T + offset[None, :],
        scales=scene.scales.copy(),
        rotations=quat_multiply(q_tilt, scene.rotations),
        opacities=scene.opacities.copy(),
        colors=scene.colors.copy(),
    )

    tmp_ply = Path("data") / "_test_tilted_warehouse.ply"
    save_3dgs_ply(tilted_scene, tmp_ply)
    assert tmp_ply.exists() and tmp_ply.stat().st_size > 10000

    loaded, info = load_3dgs_ply(tmp_ply, auto_align_ground=True, return_align_info=True)
    assert info is not None
    print(
        f"  Loaded PLY ({len(loaded.means):,} splats) | "
        f"True tilt=24.00 deg, Recovered={info.tilt_deg:.2f} deg | "
        f"Inliers={info.inlier_count} ({info.inlier_ratio:.1%})"
    )
    assert abs(info.tilt_deg - 24.0) < 1.2, f"Expected ~24 deg tilt recovery, got {info.tilt_deg:.2f}"

    # Verify floor splats now sit tightly near Z = 0.0 m
    orig_floor_mask = scene.means[:, 2] < 0.02
    aligned_floor_z = loaded.means[orig_floor_mask, 2]
    med_z = float(np.median(aligned_floor_z))
    std_z = float(np.std(aligned_floor_z))
    print(f"  Aligned floor Z: median={med_z:+.4f} m, std={std_z:.4f} m")
    assert abs(med_z) < 0.03 and std_z < 0.03, f"Floor not level: med={med_z}, std={std_z}"

    # Clean up temporary test PLY
    tmp_ply.unlink(missing_ok=True)

    # Verify auto room-scale calibration & floor-supported navigable start/goal discovery
    shrunk = GaussianScene(
        means=loaded.means * 0.4,
        scales=loaded.scales * 0.4,
        rotations=loaded.rotations,
        opacities=loaded.opacities,
        colors=loaded.colors,
    )
    cal_scene, factor = calibrate_room_scale(shrunk, target_ceiling_m=2.6)
    assert factor > 2.0, f"Expected upscale factor > 2.0 on shrunk scene, got {factor:.2f}"
    bounds = estimate_navigable_bounds(loaded, z_min=-0.15, z_max=1.35, min_opacity=0.25)
    obs2d = project_to_2d_obstacles(loaded, z_min=0.16, z_max=1.25, min_opacity=0.25)
    st_xy, gl_xy, occ_nav, _, _ = find_navigable_start_goal(loaded, obs2d, bounds=bounds, robot_radius=0.26)
    assert float(np.hypot(gl_xy[0] - st_xy[0], gl_xy[1] - st_xy[1])) > 4.0
    c_st, _, _ = obs2d.query_clearance_and_grad(np.array(st_xy), robot_radius=0.26)
    c_gl, _, _ = obs2d.query_clearance_and_grad(np.array(gl_xy), robot_radius=0.26)
    assert c_st > 0.0 and c_gl > 0.0 and occ_nav.shape[0] > 10
    print(f"  Auto-scale={factor:.2f}x | Auto-route {tuple(round(v, 2) for v in st_xy)} -> {tuple(round(v, 2) for v in gl_xy)} (clr={c_st:.2f}/{c_gl:.2f}m)")
    print("  [PASS] PLY round-trip, RANSAC ground alignment, auto-scale & floor-supported routing verified.")


def test_m4_1_large_voxel_downsample() -> None:
    print("\n--- [Test 2/4] M4-1 500,000-Gaussian 3D Voxel Downsampling Speed & Coverage ---")
    rng = np.random.default_rng(123)
    n_big = 500_000
    means = rng.uniform([0.0, 0.0, 0.0], [14.0, 10.0, 2.5], size=(n_big, 3))
    scales = rng.uniform(0.01, 0.05, size=(n_big, 3))
    rots = np.tile([1.0, 0.0, 0.0, 0.0], (n_big, 1))
    opacs = rng.uniform(0.02, 0.98, size=(n_big,))
    cols = rng.uniform(0.0, 1.0, size=(n_big, 3))
    big_scene = GaussianScene(means=means, scales=scales, rotations=rots, opacities=opacs, colors=cols)

    t0 = time.perf_counter()
    ds = voxel_downsample_scene(big_scene, voxel_size=0.10, min_opacity=0.15, max_per_voxel=1)
    ms = (time.perf_counter() - t0) * 1000.0
    print(f"  500,000 -> {len(ds.means):,} splats in {ms:.1f} ms (voxel=0.10m)")
    assert ms < 2500.0, f"Voxel downsampling too slow: {ms:.1f} ms"
    assert 20_000 <= len(ds.means) <= 360_000
    assert float(np.min(ds.opacities)) >= 0.15
    print("  [PASS] 500k 3D voxel downsampling verified.")


def test_m4_1_gsplat_renderer() -> None:
    print("\n--- [Test 3/4] M4-1 GSplatRenderer Unified API + Autograd + High-Res VLM Frame ---")
    scene = create_warehouse_3dgs_scene(seed=42)
    ren = GSplatRenderer(scene, cam_cfg=CameraConfig(width=64, height=48, chunk_size=128), backend="auto")
    print(f"  has_gsplat={has_gsplat()} | active backend={ren.backend} | device={ren.device}")

    pose = torch.tensor([1.2, 1.4, 1.15], dtype=torch.float32, device=ren.device, requires_grad=True)
    rgb, depth, alpha = ren.render(pose, use_median_depth=False)
    assert rgb.shape == (ren.cfg.height, ren.cfg.width, 3)
    assert depth.shape == (ren.cfg.height, ren.cfg.width)
    assert alpha.shape == (ren.cfg.height, ren.cfg.width)

    loss = rgb.mean() + 0.1 * depth.mean()
    loss.backward()
    assert pose.grad is not None and torch.isfinite(pose.grad).all()
    print(f"  Autograd pose.grad = {pose.grad.detach().cpu().numpy().round(5)}")
    del rgb, depth, alpha, loss
    if ren.device.type == "cuda":
        torch.cuda.empty_cache()

    # High-res VLM RGB frame
    t0 = time.perf_counter()
    vlm_img = ren.render_vlm_rgb(np.array([1.2, 1.4, 1.15]), width=384, height=288)
    vlm_ms = (time.perf_counter() - t0) * 1000.0
    assert vlm_img.shape == (288, 384, 3) and vlm_img.dtype == np.uint8
    print(f"  VLM RGB frame 384x288 rendered in {vlm_ms:.1f} ms")
    print("  [PASS] GSplatRenderer verified.")


def test_m4_2_vla_json_and_coords() -> None:
    print("\n--- [Test 4/4] M4-2 VLA Coordinate Transforms, Prompting & JSON Sanitizer ---")
    pose = np.array([3.0, 4.0, np.pi / 2.0])
    ego = np.array([[1.0, 0.0], [1.0, 0.5], [2.0, -0.5]])
    world = ego_to_world_waypoints(pose, ego)
    ego_back = world_to_ego_waypoints(pose, world)
    assert np.allclose(ego, ego_back, atol=1e-9)
    # Facing +Y: (+1 fwd, +0.5 left) -> world (3.0 - 0.5, 4.0 + 1.0) = (2.5, 5.0)
    assert np.allclose(world[1], [2.5, 5.0], atol=1e-9)

    cfg = VLAConfig(backend="mock")
    raw_fenced = """Here is my plan:
    ```json
    {
      "semantic_action": "DETOUR_LEFT",
      "waypoints_ego": [[0.6, 0.1], [1.2, 0.35], [1.8, 0.5], [2.3, 0.4]],
      "target_speed": 0.85,
      "task_complete": false,
      "reasoning": "Avoid orange crate on the right."
    }
    ```
    """
    act = parse_vla_json_response(raw_fenced, pose, cfg)
    assert act.parse_ok and act.semantic_action == "DETOUR_LEFT" and len(act.waypoints_ego) == 4
    assert abs(act.target_speed - 0.85) < 1e-6

    # Malformed response must fall back safely without raising
    act_bad = parse_vla_json_response("NOT_JSON_AT_ALL", pose, cfg)
    assert not act_bad.parse_ok and act_bad.semantic_action == "YIELD" and act_bad.target_speed <= 0.25

    # Natural-language Chinese + English landmark ordering test
    vla = VLAPlanner(cfg=cfg, scene_name="warehouse", goal_xy=(12.6, 8.6))
    lms = vla.reset_mission("先穿过1号门，然后从蓝墙下方走廊绕行，经过货架和2号门，最后到达终点。")
    lm_names = [lm.name for lm in lms]
    print(f"  Parsed Chinese multi-step landmarks: {lm_names}")
    assert lm_names[0] == "gate_1" and "south_corridor" in lm_names and "gate_2" in lm_names and lm_names[-1] == "dispatch_goal"

    sys_p, usr_p = build_vla_prompts("Pass Gate 1 and reach goal.", pose, 0.5, goal_xy=(12.6, 8.6))
    assert "waypoints_ego" in sys_p and "Final goal compass" in usr_p

    # Verify Route A subgoal cue formatting, intermediate connector retention & reverse landmarks
    lms_en = vla.reset_mission(default_instruction_for_scene("warehouse"))
    en_names = [lm.name for lm in lms_en]
    assert "gate_1" in en_names and "zone2_entry" in en_names and "south_corridor" in en_names and "gate_2" in en_names
    sg_desc = format_subgoal_desc(pose, lms_en[0])
    assert sg_desc is not None and "gate_1" in sg_desc and "bearing=" in sg_desc
    _, usr_sg = build_vla_prompts("Pass Gate 1.", pose, 0.5, goal_xy=(12.6, 8.6), subgoal_desc=sg_desc)
    assert "Current active subgoal cue:" in usr_sg and "gate_1" in usr_sg
    rev_lms = build_reverse_landmarks("warehouse", (1.2, 1.4))
    assert rev_lms[0].name == "gate_2" and rev_lms[-1].name == "start_goal" and rev_lms[-1].xy == (1.2, 1.4)

    # Verify non-stop long YIELD arcs enforce cruise floor >= 0.50 m/s while STOP and short holds stay cautious
    long_ego = np.array([[0.5, 0.0], [1.0, 0.0], [1.5, 0.0], [2.0, 0.0]], dtype=np.float64)
    yield_long = VLAAction(
        waypoints_ego=long_ego,
        waypoints_world=ego_to_world_waypoints(pose, long_ego),
        semantic_action="YIELD",
        target_speed=0.20,
    )
    traj_long = vla_action_to_local_trajectory(pose, 0.0, yield_long, dt=0.04)
    assert float(np.max(traj_long.v)) >= 0.50, f"Expected cruise floor >= 0.50, got {float(np.max(traj_long.v)):.3f}"

    short_ego = np.array([[0.20, 0.0], [0.40, 0.0]], dtype=np.float64)
    yield_short = VLAAction(
        waypoints_ego=short_ego,
        waypoints_world=ego_to_world_waypoints(pose, short_ego),
        semantic_action="YIELD",
        target_speed=0.20,
    )
    traj_short = vla_action_to_local_trajectory(pose, 0.0, yield_short, dt=0.04)
    assert float(np.max(traj_short.v)) <= 0.30, f"Expected short hold <= 0.30, got {float(np.max(traj_short.v)):.3f}"

    stop_act = VLAAction(
        waypoints_ego=long_ego,
        waypoints_world=ego_to_world_waypoints(pose, long_ego),
        semantic_action="STOP",
        target_speed=0.0,
        task_complete=True,
    )
    traj_stop = vla_action_to_local_trajectory(pose, 0.0, stop_act, dt=0.04)
    assert float(np.max(np.abs(traj_stop.v))) == 0.0

    # Verify short-horizon motion history formatting (empty, NORMAL, STALLED) & prompt injection
    h_empty = format_motion_history([], pose)
    assert "mission start" in h_empty and "NORMAL" in h_empty
    h_norm = format_motion_history(
        [
            HistoryStep(np.array([0.0, 0.0, 0.0]), "MOVE_FORWARD", 0.85, np.array([2.0, 0.0])),
            HistoryStep(np.array([0.55, 0.0, 0.0]), "TURN_LEFT", 0.72, np.array([1.8, 0.5])),
        ],
        np.array([1.10, 0.15, 0.20]),
    )
    assert "step -2:" in h_norm and "step -1:" in h_norm and "Progress status: NORMAL" in h_norm
    h_stall = format_motion_history(
        [
            HistoryStep(np.array([1.0, 1.0, 0.0]), "DETOUR_LEFT", 0.55, np.array([1.5, 0.4])),
            HistoryStep(np.array([1.04, 1.02, 0.1]), "DETOUR_RIGHT", 0.55, np.array([1.5, -0.4])),
        ],
        np.array([1.05, 1.01, -0.05]),
    )
    assert "Progress status: STALLED" in h_stall
    _, usr_hist = build_vla_prompts("Pass Gate 1.", pose, 0.5, subgoal_desc=sg_desc, history_desc=h_stall)
    assert "Recent motion history" in usr_hist and "STALLED" in usr_hist

    # Verify narrow-gate CBF-QP soft-buffer keeps positive forward speed without head-on stall
    rcfg = RoverConfig()
    cbf = GaussianCBFSafetyFilter(rcfg)
    # Two opposing gatepost Gaussians at y=+0.45 and y=-0.45 around x=0.15 (gap clearance ~0.03m beyond 0.22m radius!)
    gate_scene = GaussianScene(
        means=np.array([[0.15, 0.45, 0.5], [0.15, -0.45, 0.5]], dtype=np.float64),
        scales=np.array([[0.10, 0.10, 0.20], [0.10, 0.10, 0.20]], dtype=np.float64),
        rotations=np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
        opacities=np.array([0.9, 0.9], dtype=np.float64),
        colors=np.array([[0.8, 0.2, 0.2], [0.8, 0.2, 0.2]], dtype=np.float64),
    )
    obs_gate = project_to_2d_obstacles(gate_scene, z_min=0.05, z_max=1.25, min_opacity=0.25, n_sigma=2.0)
    v_gate, w_gate, _, clr_gate = cbf.filter(np.array([0.0, 0.0, 0.0]), (0.70, 0.0), obs_gate)
    assert clr_gate > 0.0 and v_gate >= 0.32 and abs(w_gate) < 0.25, (
        f"Narrow-gate CBF stalled or bounced: v={v_gate:.3f}, w={w_gate:.3f}, clr={clr_gate:.3f}"
    )
    print(f"  Narrow-gate CBF pass-through OK: v={v_gate:.2f} m/s, w={w_gate:+.2f} rad/s, clr={clr_gate:.3f} m")
    print("  [PASS] VLA coordinate transforms, motion history, narrow-gate CBF & JSON sanitizer verified.")


def test_async_reanchor_and_watchdog() -> None:
    print("\n--- [Test 5/6] Async VLA Re-Anchoring, Delayed/Threaded Modes & Watchdog ---")
    # 1. Re-anchoring drops already-passed waypoints and keeps remaining ones in current ego frame
    pose_req = np.array([1.0, 1.0, 0.0], dtype=np.float64)
    pose_now = np.array([2.2, 1.0, 0.0], dtype=np.float64)
    orig_ego = np.array([[0.5, 0.0], [1.0, 0.1], [1.8, 0.2], [2.4, 0.0]], dtype=np.float64)
    orig_world = ego_to_world_waypoints(pose_req, orig_ego)
    from vla_planner import VLAAction

    delayed_act = VLAAction(
        waypoints_ego=orig_ego,
        waypoints_world=orig_world,
        semantic_action="MOVE_FORWARD",
        target_speed=0.8,
        parse_ok=True,
    )
    re_act = reanchor_delayed_action(delayed_act, pose_now, min_forward_m=0.12)
    # Only world x=2.8 and x=3.4 remain >= 0.12m ahead of x=2.2
    assert len(re_act.waypoints_ego) == 2
    assert np.allclose(re_act.waypoints_ego[:, 0], [0.6, 1.2], atol=1e-6)
    assert np.allclose(re_act.waypoints_world[:, 0], [2.8, 3.4], atol=1e-6)

    # All-passed case falls back to short forward hold (never reverse)
    pose_far = np.array([5.0, 1.0, 0.0], dtype=np.float64)
    re_far = reanchor_delayed_action(delayed_act, pose_far, min_forward_m=0.12)
    assert len(re_far.waypoints_ego) >= 1 and float(np.all(re_far.waypoints_ego[:, 0] > -1e-6))

    # 2. sim_delayed + outage window Watchdog state machine: HEALTHY -> STALE_DEGRADED -> FAILED_SAFE_STOP -> HEALTHY
    dummy_rgb = np.full((36, 48, 3), 128, dtype=np.uint8)
    vla = VLAPlanner(cfg=VLAConfig(backend="mock"), scene_name="warehouse", goal_xy=(12.6, 8.6))
    vla.reset_mission("Pass Gate 1 and reach goal.")
    acfg = AsyncRuntimeConfig(
        mode="sim_delayed",
        slow_period_s=0.5,
        sim_latency_s=0.4,
        sim_outage_window=(1.2, 5.6),
        watchdog=WatchdogConfig(stale_warn_s=1.0, hard_timeout_s=2.4, max_consecutive_failures=4),
    )
    planner = AsyncSlowPlanner(vla, cfg=acfg)
    statuses = []
    delivered_t = []
    for k in range(200):  # 0.00 -> 7.96 s
        t = k * 0.04
        pose = np.array([1.2 + 0.1 * (t if t < 1.5 else 1.5), 1.4, 0.8], dtype=np.float64)
        frame = SensorFrame(timestamp_s=t, pose_belief=pose, v_act=0.2, omega_act=0.0, rgb_uint8=dummy_rgb)
        if k == 0:
            assert planner.needs_vlm_frame(t) is True
        elif k == 1:
            assert planner.needs_vlm_frame(t) is False
        act, st, is_new = planner.step(frame, "Pass Gate 1 and reach goal.")
        statuses.append(st)
        if is_new and act is not None:
            delivered_t.append(t)

    assert WatchdogStatus.HEALTHY in statuses
    assert WatchdogStatus.STALE_DEGRADED in statuses
    assert WatchdogStatus.FAILED_SAFE_STOP in statuses
    # Must recover back to HEALTHY after outage ends at t=5.6s
    assert statuses[-1] == WatchdogStatus.HEALTHY, f"Did not recover: final={statuses[-1]}"
    assert any(0.36 <= td <= 0.44 for td in delivered_t), f"Expected first delayed delivery near 0.4s, got {delivered_t[:3]}"
    planner.close()

    # 3. Non-blocking threaded mode sanity check
    vla_t = VLAPlanner(cfg=VLAConfig(backend="mock"), scene_name="warehouse", goal_xy=(12.6, 8.6))
    t_planner = AsyncSlowPlanner(vla_t, cfg=AsyncRuntimeConfig(mode="threaded", slow_period_s=0.4))
    got_threaded = False
    for k in range(15):
        t = k * 0.04
        frame = SensorFrame(
            timestamp_s=t, pose_belief=np.array([1.2, 1.4, 1.0]), v_act=0.0, omega_act=0.0, rgb_uint8=dummy_rgb
        )
        act, _, is_new = t_planner.step(frame, "Pass Gate 1 and reach goal.")
        if is_new and act is not None:
            got_threaded = True
            break
        time.sleep(0.02)
    t_planner.wait_for_inflight(timeout_s=1.0)
    if not got_threaded:
        frame = SensorFrame(
            timestamp_s=0.60, pose_belief=np.array([1.2, 1.4, 1.0]), v_act=0.0, omega_act=0.0, rgb_uint8=dummy_rgb
        )
        act, _, is_new = t_planner.step(frame, "Pass Gate 1 and reach goal.")
        got_threaded = bool(is_new and act is not None)
    t_planner.close()
    assert got_threaded, "Threaded AsyncSlowPlanner failed to deliver a plan"
    print("  [PASS] Re-anchoring, sim_delayed Watchdog recovery & threaded mode verified.")


def test_m4_3_collector_and_trainer_dry_run() -> None:
    print("\n--- [Test 6/6] M4-3 Waypoint Labeling + Mini Expert Dataset + Trainer Validation ---")
    # Verify exact arc-length ego waypoint extraction along a straight +X path
    xs = np.linspace(0.0, 4.0, 41)
    xy = np.column_stack([xs, np.zeros_like(xs)])
    pose = np.array([0.0, 0.0, 0.0])
    wps = extract_future_arc_waypoints(xy, 0, pose, offsets_m=(0.55, 1.10, 1.65, 2.20))
    assert np.allclose(wps[:, 0], [0.55, 1.10, 1.65, 2.20], atol=1e-6)
    assert np.allclose(wps[:, 1], 0.0, atol=1e-6)

    sa_fwd, spd_fwd, _ = label_semantic_action(wps, v_act=0.8, rem_dist_m=3.5)
    sa_start, spd_start, _ = label_semantic_action(wps, v_act=0.0, rem_dist_m=5.0)
    sa_stop, spd_stop, _ = label_semantic_action(wps, v_act=0.05, rem_dist_m=0.2)
    assert sa_fwd == "MOVE_FORWARD" and spd_fwd >= 0.45
    assert sa_start == "MOVE_FORWARD" and spd_start >= 0.45, f"Start mislabeled: {sa_start} {spd_start}"
    assert sa_stop == "STOP" and spd_stop == 0.0

    # Mini 2-episode expert generation & trainer validator check (cleaned up immediately)
    tmp_dir = Path("data") / "_test_vla_mini"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    try:
        train_p, val_p, stats = collect_expert_dataset(
            out_dir=tmp_dir,
            scenes=["courtyard"],
            num_episodes=2,
            img_width=192,
            img_height=144,
            sample_stride=25,
            dynamic_obstacles=False,
            max_unmapped=0,
            val_ratio=0.5,
            seed=77,
        )
        assert stats["train_episodes"] == 1 and stats["val_episodes"] == 1
        import json as _json
        for jp in (train_p, val_p):
            recs = [_json.loads(line) for line in jp.read_text(encoding="utf-8").splitlines() if line.strip()]
            assert len(recs) > 0
            assert all("Current active subgoal cue:" in r["user"] for r in recs), f"Missing subgoal cue in {jp.name}"
            assert all("Recent motion history" in r["user"] for r in recs), f"Missing motion history in {jp.name}"

        # Also smoke-test 1 DAgger episode with sim_delayed + unmapped crate + motion history
        dag_p, merged_p, _ = collect_dagger_dataset(
            out_dir=tmp_dir,
            scenes=["courtyard"],
            num_episodes=1,
            dagger_round=1,
            vla_cfg=VLAConfig(backend="mock", mock_noise_std=0.10, mock_hallucination_prob=0.15),
            img_width=192,
            img_height=144,
            dynamic_obstacles=False,
            max_unmapped=1,
            sim_latency_s=0.40,
            seed=99,
        )
        assert dag_p.exists() and merged_p is not None and merged_p.exists()
        dag_recs = [_json.loads(line) for line in dag_p.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(dag_recs) > 0 and all("Recent motion history" in r["user"] for r in dag_recs)

        sys.path.insert(0, str(Path(__file__).resolve().parent / "remote_4090"))
        from train_vla_lora import validate_dataset

        report = validate_dataset(tmp_dir, merged_p, val_p)
        assert report["train"]["json_parse_rate"] == 1.0
        assert report["val"]["json_parse_rate"] == 1.0
        assert report["episode_overlap"] == [], f"Leakage detected: {report['episode_overlap']}"
        print(
            f"  Mini dataset + DAgger OK: merged_train={report['train']['count']} "
            f"(dagger={len(dag_recs)}) val={report['val']['count']} overlap={report['episode_overlap']}"
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    print("  [PASS] M4-3 collector labels, episode-disjoint split & trainer dry-run verified.")


if __name__ == "__main__":
    test_m4_1_ply_and_ground_alignment()
    test_m4_1_large_voxel_downsample()
    test_m4_1_gsplat_renderer()
    test_m4_2_vla_json_and_coords()
    test_async_reanchor_and_watchdog()
    test_m4_3_collector_and_trainer_dry_run()
    print("\nALL V4 UNIT & INTEGRATION TESTS PASSED!")
