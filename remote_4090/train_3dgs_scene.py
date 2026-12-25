#!/usr/bin/env python3
"""M4-1 Remote RTX 4090 Script: Train & Post-Process Real 3DGS Scenes (.ply).

Supports two primary workflows on the remote Linux RTX 4090 (24 GB):
1. `train`: Wraps `nerfstudio` (`ns-train splatfacto` + `ns-export gaussian-splat`) OR
   `gsplat` official `simple_trainer.py` on a COLMAP dataset directory (Mip-NeRF 360,
   ScanNet, Replica, or custom phone video processed with COLMAP) to produce a standard
   500k~1.5M Gaussian `.ply` file.
2. `postprocess`: Runs our exact `gaussian_scene.py` RANSAC ground-plane leveling
   (`align_scene_to_ground`) + optional metric calibration + 3D voxel downsampling
   (`voxel_downsample_scene`) to export:
   - `<name>_aligned_full.ply` (full high-res scene for 4090 `gsplat`)
   - `<name>_aligned_local.ply` (voxel-thinned scene ready to copy to local `D:\运控学习\data\`)
   - `<name>_topdown_check.png` (2D obstacle & bounds sanity-check plot)
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

# Allow importing repository modules whether launched from repo root or remote_4090/
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gaussian_scene import (
    estimate_navigable_bounds,
    find_navigable_start_goal,
    load_3dgs_ply,
    project_to_2d_obstacles,
    save_3dgs_ply,
    voxel_downsample_scene,
)


def run_nerfstudio_splatfacto(
    colmap_dir: Path,
    work_dir: Path,
    max_iters: int = 30000,
    data_parser: str = "colmap",
) -> Path:
    """Train a 3DGS scene via Nerfstudio `splatfacto` and export standard `.ply`."""
    ns_train = shutil.which("ns-train")
    ns_export = shutil.which("ns-export")
    if ns_train is None or ns_export is None:
        raise RuntimeError(
            "Nerfstudio CLI (`ns-train` / `ns-export`) not found. "
            "Install with `INSTALL_NERFSTUDIO=1 bash remote_4090/setup_4090_env.sh` "
            "or run `--mode postprocess --input-ply <existing.ply>`."
        )

    work_dir.mkdir(parents=True, exist_ok=True)
    exp_name = colmap_dir.name
    train_cmd = [
        ns_train,
        "splatfacto",
        "--data", str(colmap_dir),
        "--output-dir", str(work_dir),
        "--experiment-name", exp_name,
        "--max-num-iterations", str(max_iters),
        "--viewer.quit-on-train-completion", "True",
        data_parser,
    ]
    print("[M4-1 Train] Executing:", " ".join(train_cmd))
    subprocess.run(train_cmd, check=True)

    # Locate newest config.yml emitted by ns-train
    configs = sorted(work_dir.rglob("config.yml"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not configs:
        raise FileNotFoundError(f"Could not locate Nerfstudio config.yml under {work_dir}")
    cfg_path = configs[0]

    export_dir = work_dir / "exported_ply"
    export_dir.mkdir(parents=True, exist_ok=True)
    export_cmd = [
        ns_export,
        "gaussian-splat",
        "--load-config", str(cfg_path),
        "--output-dir", str(export_dir),
    ]
    print("[M4-1 Export] Executing:", " ".join(export_cmd))
    subprocess.run(export_cmd, check=True)

    ply_files = sorted(export_dir.glob("*.ply"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not ply_files:
        raise FileNotFoundError(f"No .ply file exported under {export_dir}")
    return ply_files[0]


def postprocess_ply(
    input_ply: Path,
    out_dir: Path,
    scale_factor: float = 1.0,
    auto_scale: bool = False,
    up_hint: Optional[Tuple[float, float, float]] = None,
    min_opacity: float = 0.08,
    local_voxel_size: float = 0.05,
    local_max_gaussians: int = 32000,
    z_min: float = 0.16,
    z_max: float = 1.25,
) -> Tuple[Path, Path]:
    """Level ground plane, clean floaters, and save full (4090) + local (Windows D:) .ply files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = input_ply.stem

    print(f"[M4-1 Post] Loading raw PLY: {input_ply} ...")
    scene_full, align_info = load_3dgs_ply(
        input_ply,
        min_opacity=min_opacity,
        auto_align_ground=True,
        scale_factor=scale_factor,
        auto_scale=auto_scale,
        up_hint=up_hint,
        return_align_info=True,
    )
    assert align_info is not None
    print(
        f"[M4-1 Post] Loaded {len(scene_full.means):,} valid splats | "
        f"Ground tilt corrected: {align_info.tilt_deg:.2f} deg | "
        f"Metric scale: {align_info.scale_factor:.2f}x | "
        f"Floor normal: {np.round(align_info.plane_normal, 3)} | "
        f"Inliers: {align_info.inlier_count:,} ({align_info.inlier_ratio:.1%})"
    )

    full_out = out_dir / f"{stem}_aligned_full.ply"
    save_3dgs_ply(scene_full, full_out)
    print(f"[M4-1 Post] Saved 4090 full PLY : {full_out} ({len(scene_full.means):,} Gaussians)")

    scene_local = voxel_downsample_scene(
        scene_full,
        voxel_size=local_voxel_size,
        min_opacity=max(min_opacity, 0.20),
        max_gaussians=local_max_gaussians,
    )
    local_out = out_dir / f"{stem}_aligned_local.ply"
    save_3dgs_ply(scene_local, local_out)
    print(f"[M4-1 Post] Saved local D: PLY  : {local_out} ({len(scene_local.means):,} Gaussians)")

    # Save a quick top-down 2D obstacle projection + auto navigable route check image
    bounds = estimate_navigable_bounds(
        scene_local, z_min=-0.15, z_max=1.35, min_opacity=0.25, margin=0.35, percentile_clip=2.0
    )
    obs_2d = project_to_2d_obstacles(
        scene_local, z_min=z_min, z_max=z_max, min_opacity=0.28, max_scale=0.45, n_sigma=1.7
    )
    auto_start, auto_goal, _, _, _ = find_navigable_start_goal(
        scene_local, obs_2d, bounds=bounds, robot_radius=0.26, resolution=0.10
    )
    print(
        f"[M4-1 Post] Auto navigable route: Start={tuple(round(v, 2) for v in auto_start)} -> "
        f"Goal={tuple(round(v, 2) for v in auto_goal)} | Obstacles2D={len(obs_2d.centers):,}"
    )
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=120)
        axes[0].scatter(
            scene_local.means[:, 0], scene_local.means[:, 2], s=1.0, c=scene_local.colors, alpha=0.5
        )
        axes[0].axhline(0.0, color="#2CA02C", linestyle="--", label="Aligned Floor (Z=0)")
        axes[0].axhline(z_min, color="#FF8C00", linestyle=":", label=f"z_min={z_min}m")
        axes[0].axhline(z_max, color="#D62728", linestyle=":", label=f"z_max={z_max}m")
        axes[0].set_xlim(bounds[0] - 0.5, bounds[1] + 0.5)
        axes[0].set_ylim(-0.6, 3.4)
        axes[0].set_xlabel("X (m)")
        axes[0].set_ylabel("Z (m)")
        axes[0].set_title(f"Side View (Tilt Corrected {align_info.tilt_deg:.1f} deg)")
        axes[0].legend(fontsize=8)
        axes[0].grid(True, linestyle=":", alpha=0.4)

        if len(obs_2d.centers) > 0:
            axes[1].scatter(obs_2d.centers[:, 0], obs_2d.centers[:, 1], s=4.0, c=obs_2d.colors, alpha=0.75)
        axes[1].scatter([auto_start[0]], [auto_start[1]], color="#2CA02C", s=80, zorder=6, label="Auto Start")
        axes[1].scatter([auto_goal[0]], [auto_goal[1]], color="#FF7F0E", s=120, marker="*", zorder=6, label="Auto Goal")
        axes[1].legend(fontsize=8)
        axes[1].set_xlim(bounds[0], bounds[1])
        axes[1].set_ylim(bounds[2], bounds[3])
        axes[1].set_aspect("equal")
        axes[1].set_xlabel("X (m)")
        axes[1].set_ylabel("Y (m)")
        axes[1].set_title(f"Top-Down Navigable Obstacles ({len(obs_2d.centers):,} 2D ellipses)")
        axes[1].grid(True, linestyle=":", alpha=0.4)

        preview_png = out_dir / f"{stem}_alignment_check.png"
        fig.tight_layout()
        fig.savefig(preview_png)
        plt.close(fig)
        print(f"[M4-1 Post] Saved sanity plot   : {preview_png}")
    except Exception as exc:
        print(f"[M4-1 Post] Skipped sanity plot ({exc})")

    return full_out, local_out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M4-1 3DGS Training & Ground-Alignment Postprocessing")
    parser.add_argument("--mode", choices=["train", "postprocess"], default="postprocess")
    parser.add_argument("--colmap-dir", type=Path, default=None, help="COLMAP dataset dir (for --mode train)")
    parser.add_argument("--input-ply", type=Path, default=None, help="Existing 3DGS .ply (for --mode postprocess)")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "real_scenes")
    parser.add_argument("--max-iters", type=int, default=30000)
    parser.add_argument("--scale-factor", type=float, default=1.0, help="Metric scale calibration factor")
    parser.add_argument("--auto-scale", action="store_true", help="Auto-calibrate uncalibrated COLMAP room scale")
    parser.add_argument(
        "--up-hint",
        type=float,
        nargs=3,
        default=None,
        metavar=("UX", "UY", "UZ"),
        help="Optional up vector hint (e.g. 0 -1 0 for OpenCV Y-down COLMAP exports)",
    )
    parser.add_argument("--local-voxel-size", type=float, default=0.06)
    parser.add_argument("--local-max-gaussians", type=int, default=35000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    up_hint = tuple(args.up_hint) if args.up_hint is not None else None

    if args.mode == "train":
        if args.colmap_dir is None:
            raise ValueError("--colmap-dir is required when --mode train")
        raw_ply = run_nerfstudio_splatfacto(args.colmap_dir, args.out_dir / "ns_work", max_iters=args.max_iters)
        postprocess_ply(
            raw_ply,
            args.out_dir,
            scale_factor=args.scale_factor,
            auto_scale=args.auto_scale,
            up_hint=up_hint,
            local_voxel_size=args.local_voxel_size,
            local_max_gaussians=args.local_max_gaussians,
        )
    else:
        if args.input_ply is None:
            raise ValueError("--input-ply is required when --mode postprocess")
        postprocess_ply(
            args.input_ply,
            args.out_dir,
            scale_factor=args.scale_factor,
            auto_scale=args.auto_scale,
            up_hint=up_hint,
            local_voxel_size=args.local_voxel_size,
            local_max_gaussians=args.local_max_gaussians,
        )


if __name__ == "__main__":
    main()
