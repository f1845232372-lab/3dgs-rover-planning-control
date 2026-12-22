"""Verification suite for V4 engineering foundation (M4-1 + M4-2)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from gaussian_scene import (
    GaussianScene,
    align_scene_to_ground,
    create_warehouse_3dgs_scene,
    load_3dgs_ply,
    quat_multiply,
    quats_to_rot_mats,
    rot_mat_to_quat,
    save_3dgs_ply,
    voxel_downsample_scene,
)
from gsplat_renderer import GSplatRenderer, has_gsplat
from vla_planner import (
    VLAConfig,
    VLAPlanner,
    build_vla_prompts,
    ego_to_world_waypoints,
    parse_vla_json_response,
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
    print("  [PASS] PLY round-trip & RANSAC ground alignment verified.")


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
    ren = GSplatRenderer(scene, backend="auto")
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
    print("  [PASS] VLA coordinate transforms, JSON sanitizer & semantic parser verified.")


if __name__ == "__main__":
    test_m4_1_ply_and_ground_alignment()
    test_m4_1_large_voxel_downsample()
    test_m4_1_gsplat_renderer()
    test_m4_2_vla_json_and_coords()
    print("\nALL M4-1 & M4-2 UNIT TESTS PASSED!")
