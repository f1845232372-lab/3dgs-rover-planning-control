#!/usr/bin/env python3
"""Summarize M4-3 single-variable ablation Monte-Carlo runs into Markdown + comparison chart."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_GROUPS: List[Tuple[str, str]] = [
    ("zero_shot", "Zero-Shot VLM"),
    ("sft_vla", "SFT-VLA (LoRA)"),
    ("dagger_vla_cbf_on", "DAgger-VLA + CBF ON"),
    ("dagger_vla_cbf_off", "DAgger-VLA + CBF OFF"),
]


def _load_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_ablation(
    ablation_dir: Path,
    sft_eval_path: Optional[Path] = None,
    dagger_eval_path: Optional[Path] = None,
) -> Tuple[Path, Path]:
    rows: List[Tuple[str, dict]] = []
    for subdir, label in DEFAULT_GROUPS:
        data = _load_json(ablation_dir / subdir / "v4_monte_carlo_summary.json")
        if data is not None:
            rows.append((label, data))

    if not rows:
        raise FileNotFoundError(
            f"No v4_monte_carlo_summary.json found under {ablation_dir}/({', '.join(g for g, _ in DEFAULT_GROUPS)})."
        )

    eval_map: Dict[str, Optional[dict]] = {
        "SFT-VLA (LoRA)": _load_json(sft_eval_path) if sft_eval_path else None,
        "DAgger-VLA (Round 1)": _load_json(dagger_eval_path) if dagger_eval_path else None,
    }

    # 1. Generate Markdown report
    lines = [
        "# M4 Single-Variable Ablation Final Report",
        "",
        "## Closed-Loop Monte-Carlo Comparison",
        "",
        "| Model / Safety Mode | Episodes | Success Rate | Zero-Collision Rate | Total Col Steps | Worst Min Clear (m) | P05 Clear (m) | Mean Path (m) | Fast Loop (Hz) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, d in rows:
        lines.append(
            f"| {label} | {d['num_episodes']} | {d['success_rate']:.1%} ({d['success_count']}/{d['num_episodes']}) | "
            f"{d['zero_collision_rate']:.1%} | {d['total_collision_steps']} | "
            f"{d['min_clearance_worst_m']:+.4f} | {d['min_clearance_p05_m']:+.4f} | "
            f"{d['mean_path_length_m']:.2f} | {d['mean_fast_hz']:.0f} |"
        )

    has_eval = any(v is not None for v in eval_map.values())
    if has_eval:
        lines.extend(
            [
                "",
                "## Offline Validation Metrics (`val.jsonl`)",
                "",
                "| Checkpoint | Eval Samples | JSON Parse Rate | Action Acc | ADE (m) | FDE (m) | Speed MAE (m/s) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for name, ev in eval_map.items():
            if ev is None:
                continue
            lines.append(
                f"| {name} | {ev.get('eval_samples', '-')} | {ev.get('json_parse_rate', 0.0):.1%} | "
                f"{ev.get('semantic_action_acc', 0.0):.1%} | {ev.get('waypoint_ade_m', float('nan')):.3f} | "
                f"{ev.get('waypoint_fde_m', float('nan')):.3f} | {ev.get('speed_mae_mps', float('nan')):.3f} |"
            )

    ablation_dir.mkdir(parents=True, exist_ok=True)
    report_path = ablation_dir / "M4_FINAL_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. Generate 2-panel side-by-side comparison bar chart
    labels = [r[0] for r in rows]
    succ_pct = np.array([r[1]["success_rate"] * 100.0 for r in rows], dtype=np.float64)
    zcol_pct = np.array([r[1]["zero_collision_rate"] * 100.0 for r in rows], dtype=np.float64)
    worst_clr = np.array([r[1]["min_clearance_worst_m"] for r in rows], dtype=np.float64)

    x = np.arange(len(labels))
    w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=130)

    ax0 = axes[0]
    b1 = ax0.bar(x - 0.5 * w, succ_pct, width=w, color="#1F77B4", edgecolor="#222222", linewidth=0.7, label="Success Rate (%)")
    b2 = ax0.bar(x + 0.5 * w, zcol_pct, width=w, color="#2CA02C", edgecolor="#222222", linewidth=0.7, label="Zero-Collision Rate (%)")
    for bars in (b1, b2):
        for bar in bars:
            val = float(bar.get_height())
            ax0.text(bar.get_x() + bar.get_width() * 0.5, val + 1.5, f"{val:.0f}%", ha="center", va="bottom", fontsize=8.0)
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, rotation=12, ha="right", fontsize=8.5)
    ax0.set_ylim(0.0, 114.0)
    ax0.set_ylabel("Rate (%)")
    ax0.set_title("Mission Success vs Zero-Collision Safety")
    ax0.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax0.legend(loc="upper left", fontsize=8.5, framealpha=0.90)

    ax1 = axes[1]
    clr_colors = ["#2CA02C" if v >= 0.0 else "#D62728" for v in worst_clr]
    bars_c = ax1.bar(x, worst_clr, width=0.52, color=clr_colors, edgecolor="#222222", linewidth=0.7, label="Worst Min Clearance (m)")
    for bar, val in zip(bars_c, worst_clr):
        y_off = 0.008 if val >= 0.0 else -0.015
        va = "bottom" if val >= 0.0 else "top"
        ax1.text(bar.get_x() + bar.get_width() * 0.5, val + y_off, f"{val:+.3f}m", ha="center", va=va, fontsize=8.0)
    ax1.axhline(0.10, color="#FF8C00", linestyle=":", linewidth=1.3, label="Tight Margin (0.10 m)")
    ax1.axhline(0.0, color="#D62728", linestyle="--", linewidth=1.3, label="Collision Boundary (0 m)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=12, ha="right", fontsize=8.5)
    ax1.set_ylabel("Worst Min Obstacle Clearance (m)")
    ax1.set_title("Worst-Case Clearance Across All Monte-Carlo Episodes")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="best", fontsize=8.5, framealpha=0.90)

    fig.suptitle("V4 / M4-3 Single-Variable Ablation: Zero-Shot vs SFT-VLA vs DAgger-VLA & CBF-QP", fontsize=11.0)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    chart_path = ablation_dir / "m4_ablation_comparison.png"
    fig.savefig(chart_path)
    plt.close(fig)

    print(f"[M4 Report] Saved: {report_path.resolve()}")
    print(f"[M4 Chart]  Saved: {chart_path.resolve()}")
    return report_path, chart_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize M4 single-variable Monte-Carlo ablation results")
    parser.add_argument("--ablation-dir", type=Path, default=Path("outputs") / "m4_ablation")
    parser.add_argument("--sft-eval", type=Path, default=Path("checkpoints") / "vla_sft_lora" / "eval_metrics.json")
    parser.add_argument("--dagger-eval", type=Path, default=Path("checkpoints") / "vla_dagger_r1_lora" / "eval_metrics.json")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    summarize_ablation(args.ablation_dir, args.sft_eval, args.dagger_eval)
