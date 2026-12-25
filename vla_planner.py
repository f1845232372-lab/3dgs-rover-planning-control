"""M4-2: Slow-System Vision-Language-Action (VLA) Planner (0.5~1.25 Hz).

Bridges natural-language multi-step navigation instructions + live 3DGS first-person
RGB images into structured local ego waypoints that drive the V3 fast control stack
(GPU MPPI + velocity-aware CBF-QP + M2 depth perception + M3 Splat-Loc).

Supported backends:
1. `mock`       : Vision-depth-aware + semantic-landmark local planner for Windows
                  closed-loop integration testing, deterministic CI, and noisy/hallucination
                  safety-filter stress tests (zero LLM weights required).
2. `remote_api` : Calls `Qwen2.5-VL-7B-Instruct` served on remote RTX 4090 via
                  OpenAI-compatible `/v1/chat/completions` (vLLM / SGLang / Ollama)
                  using `requests` with base64-encoded FPV frames.
3. `local_hf`   : Direct PyTorch/Transformers BF16 inference on RTX 4090, with optional
                  PEFT LoRA adapter loading for M4-3 SFT/DAgger checkpoints.
"""

from __future__ import annotations

import base64
import io
import json
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from controller import wrap_angle
from planner import ReferenceTrajectory, smooth_and_parameterize


VALID_SEMANTIC_ACTIONS = (
    "MOVE_FORWARD",
    "TURN_LEFT",
    "TURN_RIGHT",
    "DETOUR_LEFT",
    "DETOUR_RIGHT",
    "YIELD",
    "STOP",
)


@dataclass
class VLAConfig:
    """Configuration for the slow-system VLM/VLA navigation planner."""

    backend: str = "mock"                                     # "mock" | "remote_api" | "local_hf"
    api_url: str = "http://127.0.0.1:8000/v1/chat/completions"
    api_key: str = "EMPTY"
    model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    lora_path: Optional[str] = None                           # Optional M4-3 PEFT LoRA adapter dir
    timeout_s: float = 25.0
    max_tokens: int = 140
    temperature: float = 0.1
    num_waypoints: int = 4
    max_lookahead_m: float = 2.40
    min_waypoint_step_m: float = 0.25
    vlm_image_width: int = 384
    vlm_image_height: int = 288
    slow_period_s: float = 0.64                               # Slow-loop period (~1.56 Hz, 16 fast ticks)
    default_speed: float = 0.92
    # Mock-mode realism knobs for testing zero-shot imperfection & CBF-QP rescue
    mock_noise_std: float = 0.0                               # Gaussian XY noise on ego waypoints (m)
    mock_hallucination_prob: float = 0.0                      # Chance of emitting an obstacle-biased waypoint
    mock_seed: int = 42


@dataclass
class VLAAction:
    """Structured output produced by one slow-system VLM/VLA inference tick."""

    waypoints_ego: np.ndarray      # (M, 2) local body frame [(dx_fwd, dy_left), ...] in meters
    waypoints_world: np.ndarray    # (M, 2) world frame [(x, y), ...] in meters
    semantic_action: str           # One of VALID_SEMANTIC_ACTIONS
    target_speed: float            # Suggested cruise speed (m/s)
    subgoal_name: str = ""
    task_complete: bool = False
    reasoning: str = ""
    latency_ms: float = 0.0
    parse_ok: bool = True
    raw_response: str = ""


@dataclass
class HistoryStep:
    """Compact past slow-system state-action record for short-horizon VLA memory."""

    pose_xyyaw: np.ndarray         # (3,) [x, y, yaw] at the past slow tick
    semantic_action: str
    target_speed: float
    wp_end_ego: np.ndarray         # (2,) [dx_fwd, dy_left] endpoint of past local waypoints


@dataclass
class SemanticLandmark:
    """Named semantic checkpoint in a 3DGS scene for multi-step language instructions."""

    name: str
    xy: Tuple[float, float]
    keywords: Tuple[str, ...]
    capture_radius: float = 1.05
    description: str = ""


SCENE_LANDMARKS: Dict[str, List[SemanticLandmark]] = {
    "warehouse": [
        SemanticLandmark(
            name="gate_1",
            xy=(3.40, 4.40),
            keywords=("gate 1", "gate1", "first gate", "yellow floor", "1号门", "一号门", "红墙", "门1"),
            capture_radius=0.75,
            description="Narrow Gate #1 in the red baffle wall with yellow floor threshold",
        ),
        SemanticLandmark(
            name="zone2_entry",
            xy=(5.20, 4.55),
            keywords=("zone 2", "center crate", "middle", "中央", "二区"),
            capture_radius=1.05,
            description="Open aisle east of Gate #1 before turning south",
        ),
        SemanticLandmark(
            name="south_corridor",
            xy=(7.15, 1.15),
            keywords=("blue wall", "bottom", "south", "hairpin", "u-turn", "蓝墙", "下方", "掉头", "底部走廊"),
            capture_radius=0.85,
            description="South hairpin U-turn corridor beneath the blue baffle wall",
        ),
        SemanticLandmark(
            name="shelf_slalom_south",
            xy=(9.15, 3.80),
            keywords=("first shelf", "s-bend", "slalom", "shelv", "shelf", "货架", "蛇形", "绕行"),
            capture_radius=1.10,
            description="East passage past the lower Zone-3 hollow shelving rack",
        ),
        SemanticLandmark(
            name="shelf_slalom_north",
            xy=(7.95, 6.25),
            keywords=("upper shelf", "north aisle", "s-bend", "slalom", "shelv", "货架", "上货架", "北侧通道"),
            capture_radius=1.10,
            description="West-to-north passage approaching Gate #2",
        ),
        SemanticLandmark(
            name="gate_2",
            xy=(10.20, 7.02),
            keywords=("gate 2", "gate2", "second gate", "green wall", "2号门", "二号门", "绿墙", "门2"),
            capture_radius=0.75,
            description="Narrow Gate #2 in the green baffle wall with yellow threshold",
        ),
        SemanticLandmark(
            name="dispatch_goal",
            xy=(12.60, 8.60),
            keywords=("goal", "dispatch", "target", "end", "finish", "终点", "目标", "发货区"),
            capture_radius=0.55,
            description="Final dispatch bay goal in the northeast corner",
        ),
    ],
    "courtyard": [
        SemanticLandmark(
            name="red_wall_pass",
            xy=(4.40, 4.90),
            keywords=("red wall", "center", "红墙", "中央"),
            capture_radius=1.10,
            description="Pass east around the red partition wall",
        ),
        SemanticLandmark(
            name="gantry_corridor",
            xy=(5.20, 7.30),
            keywords=("gantry", "overhead", "beam", "龙门", "横梁"),
            capture_radius=1.10,
            description="Pass under the yellow-striped overhead gantry beam",
        ),
        SemanticLandmark(
            name="courtyard_goal",
            xy=(10.80, 8.60),
            keywords=("goal", "target", "end", "finish", "终点", "目标"),
            capture_radius=0.55,
            description="Northeast courtyard goal",
        ),
    ],
}


def default_instruction_for_scene(scene_name: str) -> str:
    """Return a rich natural-language multi-step instruction for built-in scenes."""
    if scene_name == "warehouse":
        return (
            "Pass through Gate 1 (yellow floor threshold in the red wall), turn south to "
            "round the bottom corridor under the blue wall, weave through the shelving racks, "
            "cross Gate 2 in the green wall, and stop at the dispatch bay goal."
        )
    if scene_name == "courtyard":
        return (
            "Navigate around the red wall toward the overhead gantry beam, avoid crates and "
            "moving obstacles, and stop at the northeast goal."
        )
    return "Navigate safely through the indoor 3DGS scene to the goal while avoiding all obstacles."


def ego_to_world_waypoints(pose_xyyaw: np.ndarray, waypoints_ego: np.ndarray) -> np.ndarray:
    """Transform (M, 2) rover body-frame waypoints (dx_fwd, dy_left) into world (x, y)."""
    x, y, yaw = float(pose_xyyaw[0]), float(pose_xyyaw[1]), float(pose_xyyaw[2])
    c, s = np.cos(yaw), np.sin(yaw)
    ego = np.asarray(waypoints_ego, dtype=np.float64).reshape(-1, 2)
    wx = x + c * ego[:, 0] - s * ego[:, 1]
    wy = y + s * ego[:, 0] + c * ego[:, 1]
    return np.column_stack([wx, wy])


def world_to_ego_waypoints(pose_xyyaw: np.ndarray, waypoints_world: np.ndarray) -> np.ndarray:
    """Transform (M, 2) world waypoints (x, y) into rover body frame (dx_fwd, dy_left)."""
    x, y, yaw = float(pose_xyyaw[0]), float(pose_xyyaw[1]), float(pose_xyyaw[2])
    c, s = np.cos(yaw), np.sin(yaw)
    w = np.asarray(waypoints_world, dtype=np.float64).reshape(-1, 2)
    dx = w[:, 0] - x
    dy = w[:, 1] - y
    ex = c * dx + s * dy
    ey = -s * dx + c * dy
    return np.column_stack([ex, ey])


def encode_rgb_to_base64_jpeg(rgb_uint8: np.ndarray, quality: int = 88) -> str:
    """Encode an (H, W, 3) uint8 RGB image into a base64 JPEG string for VLM APIs."""
    img = Image.fromarray(np.asarray(rgb_uint8, dtype=np.uint8), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def summarize_depth_sectors(
    depth_frame: Optional[np.ndarray],
    hit_alpha: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute coarse 3-sector (left/center/right) forward clearance summary from FPV depth."""
    if depth_frame is None:
        return {"left_m": 4.0, "center_m": 4.0, "right_m": 4.0, "min_front_m": 4.0}

    h, w = depth_frame.shape
    # Inspect middle vertical band (ignores floor tiles at bottom and ceiling/gantries at top)
    r0, r1 = int(0.32 * h), int(0.72 * h)
    band = depth_frame[r0:r1, :].astype(np.float64)
    if hit_alpha is not None:
        alp = hit_alpha[r0:r1, :]
        band = np.where(alp >= 0.45, band, 6.0)

    c1, c2 = w // 3, (2 * w) // 3
    left_m = float(np.percentile(band[:, :c1], 20))
    center_m = float(np.percentile(band[:, c1:c2], 15))
    right_m = float(np.percentile(band[:, c2:], 20))
    min_front = float(np.percentile(band[:, int(0.25 * w) : int(0.75 * w)], 10))
    return {
        "left_m": round(left_m, 2),
        "center_m": round(center_m, 2),
        "right_m": round(right_m, 2),
        "min_front_m": round(min_front, 2),
    }


def format_subgoal_desc(
    pose_xyyaw: np.ndarray,
    active_lm: Optional[SemanticLandmark],
) -> Optional[str]:
    """Format the active semantic subgoal as a concise bearing/distance prompt cue."""
    if active_lm is None:
        return None
    dx = active_lm.xy[0] - float(pose_xyyaw[0])
    dy = active_lm.xy[1] - float(pose_xyyaw[1])
    d_sg = float(np.hypot(dx, dy))
    ang_sg = float(np.degrees(wrap_angle(float(np.arctan2(dy, dx)) - float(pose_xyyaw[2]))))
    return f"{active_lm.name} ({active_lm.description}) at dist={d_sg:.2f}m, bearing={ang_sg:+.1f} deg"


def build_reverse_landmarks(
    scene_name: str,
    goal_xy: Tuple[float, float],
) -> List[SemanticLandmark]:
    """Build reversed semantic landmark sequence for reverse-route expert demonstrations."""
    base_lms = SCENE_LANDMARKS.get(scene_name, [])
    rev_mid = list(reversed(base_lms[:-1])) if len(base_lms) >= 2 else []
    rev_mid.append(
        SemanticLandmark(
            name="start_goal",
            xy=goal_xy,
            keywords=("start", "goal", "终点"),
            capture_radius=0.55,
            description="Reverse route final destination",
        )
    )
    return rev_mid


def format_motion_history(
    history: Sequence[HistoryStep],
    pose_now: np.ndarray,
    max_steps: int = 3,
) -> str:
    """Format the last 1..3 slow ticks into a compact, domain-invariant motion memory block."""
    recent = list(history[-max_steps:]) if history else []
    if not recent:
        return "Recent motion history: none (mission start).\nProgress status: NORMAL (starting mission)."

    pose_cur = np.asarray(pose_now, dtype=np.float64)
    m = len(recent)
    lines = [f"Recent motion history (oldest->newest, last {m} tick(s)):"]
    moved_list: List[float] = []
    for i, h in enumerate(recent):
        nxt = recent[i + 1].pose_xyyaw if (i + 1) < m else pose_cur
        moved = float(np.linalg.norm(nxt[:2] - h.pose_xyyaw[:2]))
        dyaw_deg = float(np.degrees(wrap_angle(float(nxt[2]) - float(h.pose_xyyaw[2]))))
        moved_list.append(moved)
        lines.append(
            f"- step -{m - i}: act={h.semantic_action}({h.target_speed:.2f}m/s), "
            f"moved={moved:.2f}m, dyaw={dyaw_deg:+.0f}deg, "
            f"prev_wp_end=({float(h.wp_end_ego[0]):.2f},{float(h.wp_end_ego[1]):+.2f})"
        )

    last_moved = moved_list[-1]
    net_2 = float(np.linalg.norm(pose_cur[:2] - recent[-2].pose_xyyaw[:2])) if m >= 2 else last_moved
    net_3 = float(np.linalg.norm(pose_cur[:2] - recent[0].pose_xyyaw[:2])) if m >= 3 else net_2
    if (m >= 2 and net_2 < 0.20) or (m >= 3 and net_3 < 0.32):
        lines.append(
            f"Progress status: STALLED (last_moved={last_moved:.2f}m, net_disp={min(net_2, net_3):.2f}m; "
            "break deadlock with a decisive detour/turn toward open space)."
        )
    elif last_moved < 0.16:
        lines.append(
            f"Progress status: LOW_PROGRESS (last_moved={last_moved:.2f}m; "
            "commit decisively along the clear gap without oscillating)."
        )
    else:
        lines.append(f"Progress status: NORMAL (last_moved={last_moved:.2f}m, steady progress).")
    return "\n".join(lines)


def build_vla_prompts(
    instruction: str,
    pose_xyyaw: np.ndarray,
    v_act: float,
    goal_xy: Optional[Tuple[float, float]] = None,
    subgoal_desc: Optional[str] = None,
    depth_summary: Optional[Dict[str, float]] = None,
    num_waypoints: int = 4,
    history_desc: Optional[str] = None,
) -> Tuple[str, str]:
    """Construct concise, deterministic system & user prompts for Qwen2.5-VL-7B."""
    system_prompt = (
        "You are the high-level slow-system Vision-Language Navigation planner for a 2D indoor ground rover "
        "operating inside a 3D Gaussian Splatting (3DGS) environment.\n"
        "A fast-system MPPI + CBF-QP safety controller executes your local waypoints at 25-80 Hz.\n"
        "Coordinate convention (rover ego frame):\n"
        "- +x is straight ahead in meters (range 0.30 to 2.40 m)\n"
        "- +y is to the rover's LEFT in meters (range -1.40 to +1.40 m); -y is to the RIGHT\n"
        "Respond with ONLY a valid JSON object matching this exact schema (no markdown, no extra text):\n"
        "{\n"
        '  "semantic_action": "MOVE_FORWARD|TURN_LEFT|TURN_RIGHT|DETOUR_LEFT|DETOUR_RIGHT|YIELD|STOP",\n'
        f'  "waypoints_ego": [[x1, y1], ..., [x{num_waypoints}, y{num_waypoints}]],\n'
        '  "target_speed": 0.75,\n'
        '  "task_complete": false,\n'
        '  "reasoning": "one concise sentence explaining what you see and why you chose the waypoints"\n'
        "}"
    )

    lines = [
        f"Mission instruction: {instruction}",
        f"Current rover pose: x={pose_xyyaw[0]:.2f} m, y={pose_xyyaw[1]:.2f} m, "
        f"yaw={np.degrees(pose_xyyaw[2]):.1f} deg, speed={v_act:.2f} m/s.",
    ]
    if goal_xy is not None:
        dx = goal_xy[0] - float(pose_xyyaw[0])
        dy = goal_xy[1] - float(pose_xyyaw[1])
        dist = float(np.hypot(dx, dy))
        rel_ang = wrap_angle(float(np.arctan2(dy, dx)) - float(pose_xyyaw[2]))
        lines.append(
            f"Final goal compass: distance={dist:.2f} m, bearing={np.degrees(rel_ang):+.1f} deg (+left / -right)."
        )
    if subgoal_desc:
        lines.append(f"Current active subgoal cue: {subgoal_desc}")
    if history_desc:
        lines.append(history_desc)
    if depth_summary:
        lines.append(
            f"Forward depth clearance summary: left={depth_summary['left_m']:.2f} m, "
            f"center={depth_summary['center_m']:.2f} m, right={depth_summary['right_m']:.2f} m."
        )
    lines.append(
        f"Inspect the attached first-person RGB camera image and output {num_waypoints} smooth, "
        "drivable local ego waypoints in JSON."
    )
    return system_prompt, "\n".join(lines)


def _extract_json_object(raw_text: str) -> Optional[dict]:
    """Extract the first valid JSON object from an LLM response string."""
    text = raw_text.strip()
    # Strip markdown ```json ... ``` fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def parse_vla_json_response(
    raw_text: str,
    pose_xyyaw: np.ndarray,
    cfg: VLAConfig,
    latency_ms: float = 0.0,
    subgoal_name: str = "",
) -> VLAAction:
    """Parse, validate, and kinematically sanitize a VLM JSON response into a `VLAAction`."""
    obj = _extract_json_object(raw_text)
    if obj is None:
        # Safe fallback: short cautious hold in front of rover
        ego_fb = np.array([[0.25, 0.0], [0.45, 0.0]], dtype=np.float64)
        return VLAAction(
            waypoints_ego=ego_fb,
            waypoints_world=ego_to_world_waypoints(pose_xyyaw, ego_fb),
            semantic_action="YIELD",
            target_speed=0.20,
            subgoal_name=subgoal_name,
            task_complete=False,
            reasoning="JSON parse failed; falling back to cautious yield.",
            latency_ms=latency_ms,
            parse_ok=False,
            raw_response=raw_text,
        )

    sem_act = str(obj.get("semantic_action", "MOVE_FORWARD")).upper().strip()
    if sem_act not in VALID_SEMANTIC_ACTIONS:
        sem_act = "MOVE_FORWARD"

    task_complete = bool(obj.get("task_complete", False))
    try:
        target_speed = float(obj.get("target_speed", cfg.default_speed))
    except Exception:
        target_speed = cfg.default_speed
    target_speed = float(np.clip(target_speed, 0.0, 1.15))
    if task_complete or sem_act == "STOP":
        target_speed = 0.0

    reasoning = str(obj.get("reasoning", "")).strip()

    raw_wps = obj.get("waypoints_ego", [])
    pts: List[List[float]] = []
    if isinstance(raw_wps, Sequence):
        for item in raw_wps:
            if isinstance(item, Sequence) and len(item) >= 2:
                try:
                    ex = float(np.clip(float(item[0]), -0.25, cfg.max_lookahead_m))
                    ey = float(np.clip(float(item[1]), -1.50, 1.50))
                    if np.isfinite(ex) and np.isfinite(ey):
                        pts.append([ex, ey])
                except Exception:
                    continue

    if not pts:
        # Synthesize nominal short ego arc from semantic_action if VLM omitted waypoints
        if sem_act in ("STOP", "YIELD"):
            pts = [[0.20, 0.0], [0.35, 0.0]]
        elif sem_act in ("TURN_LEFT", "DETOUR_LEFT"):
            pts = [[0.50, 0.20], [1.00, 0.55], [1.45, 0.90]]
        elif sem_act in ("TURN_RIGHT", "DETOUR_RIGHT"):
            pts = [[0.50, -0.20], [1.00, -0.55], [1.45, -0.90]]
        else:
            pts = [[0.55, 0.0], [1.10, 0.0], [1.65, 0.0]]

    ego_arr = np.asarray(pts, dtype=np.float64)
    # Remove duplicate consecutive points too close together
    dedup = [ego_arr[0]]
    for p in ego_arr[1:]:
        if float(np.linalg.norm(p - dedup[-1])) >= 0.08:
            dedup.append(p)
    ego_arr = np.asarray(dedup, dtype=np.float64)
    world_arr = ego_to_world_waypoints(pose_xyyaw, ego_arr)

    return VLAAction(
        waypoints_ego=ego_arr,
        waypoints_world=world_arr,
        semantic_action=sem_act,
        target_speed=target_speed,
        subgoal_name=subgoal_name,
        task_complete=task_complete,
        reasoning=reasoning,
        latency_ms=latency_ms,
        parse_ok=True,
        raw_response=raw_text,
    )


def vla_action_to_local_trajectory(
    pose_xyyaw: np.ndarray,
    v_act: float,
    action: VLAAction,
    dt: float = 0.04,
) -> ReferenceTrajectory:
    """Convert a slow-system `VLAAction` into a smooth local `ReferenceTrajectory` for MPPI/LQR."""
    x0, y0, yaw0 = float(pose_xyyaw[0]), float(pose_xyyaw[1]), float(pose_xyyaw[2])
    p0 = np.array([[x0, y0]], dtype=np.float64)
    pts = np.vstack([p0, action.waypoints_world])

    # Remove near-duplicate waypoints so CubicSpline knots are strictly increasing
    cleaned = [pts[0]]
    for pt in pts[1:]:
        if float(np.linalg.norm(pt - cleaned[-1])) >= 0.12:
            cleaned.append(pt)
    pts = np.asarray(cleaned, dtype=np.float64)

    total_len = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))) if len(pts) >= 2 else 0.0
    if action.task_complete or action.semantic_action == "STOP" or total_len < 0.16:
        # Build a short smooth hold/braking trajectory at current pose
        n_hold = 36
        t_u = np.arange(n_hold, dtype=np.float64) * dt
        return ReferenceTrajectory(
            t=t_u,
            x=np.full(n_hold, x0, dtype=np.float64),
            y=np.full(n_hold, y0, dtype=np.float64),
            theta=np.full(n_hold, yaw0, dtype=np.float64),
            v=np.zeros(n_hold, dtype=np.float64),
            omega=np.zeros(n_hold, dtype=np.float64),
            kappa=np.zeros(n_hold, dtype=np.float64),
        )

    # Break low-speed YIELD death spirals on non-stop intermediate waypoint arcs (>= 0.60 m)
    # while preserving cautious pacing for short parse-failure holds (< 0.60 m).
    min_cruise = 0.52 if total_len >= 0.60 else 0.25
    v_cap = float(np.clip(action.target_speed, min_cruise, 1.15))
    # Maintain smooth cruise velocity at the end of intermediate local VLA ribbons
    v_end = 0.0 if (action.task_complete or action.semantic_action == "STOP") else (0.60 * v_cap)
    traj = smooth_and_parameterize(
        pts,
        dt=dt,
        v_max=v_cap,
        a_max=0.95,
        a_lat_max=0.85,
        v_start=max(0.15, float(v_act)),
        init_heading=yaw0,
        v_end=v_end,
    )
    return traj


class VLAPlanner:
    """Unified slow-system VLM/VLA navigation planner (Mock / Remote 4090 API / Local HF+LoRA)."""

    def __init__(
        self,
        cfg: Optional[VLAConfig] = None,
        scene_name: str = "warehouse",
        goal_xy: Optional[Tuple[float, float]] = None,
        custom_landmarks: Optional[List[SemanticLandmark]] = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else VLAConfig()
        self.scene_name = scene_name
        self.goal_xy = goal_xy
        self.rng = np.random.default_rng(self.cfg.mock_seed)

        self._landmarks: List[SemanticLandmark] = []
        self._subgoal_idx: int = 0
        self._last_steer_sign: float = 0.0
        self._recent_poses: List[np.ndarray] = []
        self._action_history: List[HistoryStep] = []
        self._hf_model = None
        self._hf_processor = None

        self.num_calls = 0
        self.num_parse_ok = 0
        self.total_latency_ms = 0.0

        self._init_landmarks(custom_landmarks)

    def _init_landmarks(self, custom_landmarks: Optional[List[SemanticLandmark]]) -> None:
        if custom_landmarks is not None:
            self._landmarks = list(custom_landmarks)
            return
        if self.scene_name in SCENE_LANDMARKS:
            self._landmarks = list(SCENE_LANDMARKS[self.scene_name])
        elif self.goal_xy is not None:
            self._landmarks = [
                SemanticLandmark(
                    name="goal",
                    xy=self.goal_xy,
                    keywords=("goal", "target", "终点"),
                    capture_radius=0.55,
                    description="Target goal position",
                )
            ]
        else:
            self._landmarks = []

    def clear_history(self) -> None:
        """Reset short-horizon state-action memory between episodes."""
        self._recent_poses.clear()
        self._action_history.clear()

    def format_current_history(self, pose_xyyaw: np.ndarray) -> str:
        """Format the current short-horizon state-action memory relative to `pose_xyyaw`."""
        return format_motion_history(self._action_history, pose_xyyaw, max_steps=3)

    def reset_mission(self, instruction: str) -> List[SemanticLandmark]:
        """Parse natural-language instruction into an ordered semantic subgoal plan."""
        self._subgoal_idx = 0
        self._last_steer_sign = 0.0
        self.clear_history()
        text = instruction.lower()
        base_lms = SCENE_LANDMARKS.get(self.scene_name, self._landmarks)

        # Match landmarks mentioned in the instruction in order of textual appearance
        matched: List[Tuple[int, int, SemanticLandmark]] = []
        for base_idx, lm in enumerate(base_lms):
            positions = [text.find(kw.lower()) for kw in lm.keywords if text.find(kw.lower()) != -1]
            if positions:
                matched.append((min(positions), base_idx, lm))

        if len(matched) >= 2:
            matched.sort(key=lambda item: item[0])
            idxs = [item[1] for item in matched]
            if all(b >= a for a, b in zip(idxs, idxs[1:])):
                ordered = list(base_lms[idxs[0] : idxs[-1] + 1])
            else:
                ordered = [item[2] for item in matched]
            # Always append final goal if the instruction mentions intermediate cues only
            if self.goal_xy is not None:
                last_xy = ordered[-1].xy
                if float(np.hypot(last_xy[0] - self.goal_xy[0], last_xy[1] - self.goal_xy[1])) > 0.8:
                    ordered.append(
                        SemanticLandmark(
                            name="final_goal",
                            xy=self.goal_xy,
                            keywords=("goal",),
                            capture_radius=0.55,
                            description="Final navigation goal",
                        )
                    )
            self._landmarks = ordered
        else:
            # Default full semantic sequence for this scene
            self._init_landmarks(None)

        return list(self._landmarks)

    def _advance_subgoal(self, pose_xyyaw: np.ndarray) -> Optional[SemanticLandmark]:
        """Advance active semantic subgoal pointer when the rover enters capture radius."""
        if not self._landmarks:
            return None
        px, py = float(pose_xyyaw[0]), float(pose_xyyaw[1])
        while self._subgoal_idx < len(self._landmarks) - 1:
            lm = self._landmarks[self._subgoal_idx]
            if float(np.hypot(lm.xy[0] - px, lm.xy[1] - py)) <= lm.capture_radius:
                self._subgoal_idx += 1
            else:
                break
        return self._landmarks[self._subgoal_idx]

    def plan(
        self,
        instruction: str,
        rgb_uint8: np.ndarray,
        pose_xyyaw: np.ndarray,
        v_act: float,
        depth_frame: Optional[np.ndarray] = None,
        hit_alpha: Optional[np.ndarray] = None,
    ) -> VLAAction:
        """Run one slow-system VLM/VLA planning step and return a structured `VLAAction`."""
        t0 = time.perf_counter()
        active_lm = self._advance_subgoal(pose_xyyaw)
        depth_summary = summarize_depth_sectors(depth_frame, hit_alpha)
        history_desc = self.format_current_history(pose_xyyaw)

        backend = self.cfg.backend.lower().strip()
        if backend == "mock":
            action = self._plan_mock(
                instruction, rgb_uint8, pose_xyyaw, v_act, active_lm, depth_summary, depth_frame, hit_alpha
            )
        elif backend == "remote_api":
            action = self._plan_remote_api(
                instruction, rgb_uint8, pose_xyyaw, v_act, active_lm, depth_summary, history_desc
            )
        elif backend == "local_hf":
            action = self._plan_local_hf(
                instruction, rgb_uint8, pose_xyyaw, v_act, active_lm, depth_summary, history_desc
            )
        else:
            raise ValueError(f"Unknown VLA backend: {self.cfg.backend!r}")

        action.latency_ms = (time.perf_counter() - t0) * 1000.0
        self.num_calls += 1
        if action.parse_ok:
            self.num_parse_ok += 1
        self.total_latency_ms += action.latency_ms

        if len(action.waypoints_ego) > 0:
            self._action_history.append(
                HistoryStep(
                    pose_xyyaw=np.asarray(pose_xyyaw, dtype=np.float64).copy(),
                    semantic_action=action.semantic_action,
                    target_speed=float(action.target_speed),
                    wp_end_ego=np.asarray(action.waypoints_ego[-1], dtype=np.float64).copy(),
                )
            )
            if len(self._action_history) > 3:
                self._action_history.pop(0)
        return action

    def _plan_mock(
        self,
        instruction: str,
        rgb_uint8: np.ndarray,
        pose_xyyaw: np.ndarray,
        v_act: float,
        active_lm: Optional[SemanticLandmark],
        depth_summary: Dict[str, float],
        depth_frame: Optional[np.ndarray] = None,
        hit_alpha: Optional[np.ndarray] = None,
    ) -> VLAAction:
        """Egocentric vision-depth-aware + semantic-checkpoint Mock VLA for local closed-loop tests."""
        px, py, yaw = float(pose_xyyaw[0]), float(pose_xyyaw[1]), float(pose_xyyaw[2])
        target_xy = active_lm.xy if active_lm is not None else (self.goal_xy if self.goal_xy is not None else (px + 1.5, py))
        subgoal_name = active_lm.name if active_lm is not None else "goal"

        dx = float(target_xy[0]) - px
        dy = float(target_xy[1]) - py
        dist_sg = float(np.hypot(dx, dy))

        is_final = (self._subgoal_idx >= max(len(self._landmarks) - 1, 0))
        if is_final and dist_sg <= 0.42:
            ego = np.array([[0.05, 0.0], [0.10, 0.0]], dtype=np.float64)
            return VLAAction(
                waypoints_ego=ego,
                waypoints_world=ego_to_world_waypoints(pose_xyyaw, ego),
                semantic_action="STOP",
                target_speed=0.0,
                subgoal_name=subgoal_name,
                task_complete=True,
                reasoning=f"Reached final semantic goal '{subgoal_name}' ({dist_sg:.2f} m).",
                parse_ok=True,
                raw_response='{"semantic_action":"STOP","task_complete":true}',
            )

        # Bearing to active semantic subgoal in rover body frame
        bearing_world = float(np.arctan2(dy, dx))
        bearing_ego = wrap_angle(bearing_world - yaw)

        left_m = depth_summary["left_m"]
        center_m = depth_summary["center_m"]
        right_m = depth_summary["right_m"]

        # Track recent displacement so slow system detects CBF-pinned local minima and escapes cleanly
        self._recent_poses.append(pose_xyyaw[:2].copy())
        if len(self._recent_poses) > 4:
            self._recent_poses.pop(0)
        is_stalled = (
            len(self._recent_poses) >= 3
            and float(np.linalg.norm(self._recent_poses[-1] - self._recent_poses[-3])) < 0.22
        )

        # Multi-sector egocentric depth gap finder (scans 9 horizontal rays across camera FOV)
        eff_ang = float(np.clip(bearing_ego, -1.30, 1.30))
        sem_act = "MOVE_FORWARD"
        reason_extra = "corridor ahead is clear"
        out_of_fov = abs(bearing_ego) > 1.30

        if out_of_fov:
            # Subgoal lies sharply to flank or behind rover (e.g. post-outage or dead-end pocket):
            # execute explicit re-orientation turn rather than walking away down a forward-visible dead end.
            eff_ang = float(np.clip(bearing_ego, -1.35, 1.35))
            self._last_steer_sign = 1.0 if eff_ang >= 0.0 else -1.0
            sem_act = "TURN_LEFT" if eff_ang >= 0.0 else "TURN_RIGHT"
            reason_extra = (
                f"re-orienting toward out-of-FOV subgoal {subgoal_name} ({np.degrees(bearing_ego):+.0f}deg)"
            )
        elif depth_frame is not None:
            h, w = depth_frame.shape
            r0, r1 = int(0.32 * h), int(0.72 * h)
            band = depth_frame[r0:r1, :].astype(np.float64)
            if hit_alpha is not None:
                band = np.where(hit_alpha[r0:r1, :] >= 0.45, band, 6.0)

            n_bins = 9
            edges = np.linspace(0, w, n_bins + 1, dtype=int)
            fov_half = np.radians(39.0)
            # Left pixel column -> +fov_half (rover +Y left); right column -> -fov_half
            bin_angles = np.linspace(fov_half, -fov_half, n_bins)
            bin_clear = np.array(
                [float(np.percentile(band[:, edges[b] : edges[b + 1]], 15)) for b in range(n_bins)],
                dtype=np.float64,
            )
            # 3-bin rolling minimum ensures rover body width fits through the selected visual gap
            wide_clear = np.array(
                [float(np.min(bin_clear[max(0, b - 1) : min(n_bins, b + 2)])) for b in range(n_bins)],
                dtype=np.float64,
            )

            best_sub_bin = int(np.argmin(np.abs(bin_angles - bearing_ego)))
            direct_clr = float(bin_clear[best_sub_bin])
            corridor_clr = float(wide_clear[best_sub_bin])
            flank_blocked = (bearing_ego > 0.55 and left_m < 1.45) or (bearing_ego < -0.55 and right_m < 1.45)

            if is_stalled or flank_blocked or corridor_clr < min(1.85, dist_sg + 0.30) or float(np.min(bin_clear[3:6])) < 1.15:
                cand_angles = list(bin_angles)
                cand_clr = list(wide_clear)
                if float(np.max(wide_clear)) < 1.25:
                    cand_angles.extend([1.10, -1.10])
                    cand_clr.extend([left_m, right_m])

                # When stalled, prioritize deepest open visual corridor over subgoal bearing to break deadlock
                w_align = 0.28 if is_stalled else 0.95
                best_score = -1e9
                best_ang = eff_ang
                for ca, cc in zip(cand_angles, cand_clr):
                    hyst = 0.22 if (self._last_steer_sign * ca > 0.0) else 0.0
                    gap_score = min(cc, 3.8) * 1.95 - w_align * abs(ca - bearing_ego) + hyst
                    if cc < 1.35:
                        gap_score -= 6.0 * (1.35 - cc)
                    if gap_score > best_score:
                        best_score = gap_score
                        best_ang = float(ca)

                eff_ang = float(np.clip(best_ang, -1.25, 1.25))
                if is_stalled or abs(eff_ang - bearing_ego) > 0.16:
                    self._last_steer_sign = 1.0 if eff_ang >= 0.0 else -1.0
                    tag = "escape open gap" if is_stalled else f"front/flank blocked ({direct_clr:.2f}m)"
                    if eff_ang >= 0.0:
                        sem_act = "DETOUR_LEFT"
                        reason_extra = f"{tag}; steering left ({np.degrees(eff_ang):+.0f}deg)"
                    else:
                        sem_act = "DETOUR_RIGHT"
                        reason_extra = f"{tag}; steering right ({np.degrees(eff_ang):+.0f}deg)"
            else:
                self._last_steer_sign *= 0.5
        if sem_act == "MOVE_FORWARD":
            if eff_ang > 0.32:
                sem_act = "TURN_LEFT"
                reason_extra = f"turning left toward {subgoal_name} ({np.degrees(eff_ang):+.0f} deg)"
            elif eff_ang < -0.32:
                sem_act = "TURN_RIGHT"
                reason_extra = f"turning right toward {subgoal_name} ({np.degrees(eff_ang):+.0f} deg)"

        # Smooth local lookahead arc spanning up to min(max_lookahead_m, dist_sg)
        horizon_dist = min(self.cfg.max_lookahead_m, max(0.85, dist_sg))
        if out_of_fov:
            horizon_dist = min(horizon_dist, 1.25)
        elif center_m < 1.30 and abs(eff_ang) < 0.35:
            horizon_dist = min(horizon_dist, max(0.80, center_m))
        n_wp = max(3, self.cfg.num_waypoints)
        fracs = np.linspace(1.0 / n_wp, 1.0, n_wp)

        # Curving ego angle aligns smoothly from current heading toward selected visual gap
        wps_ego = np.empty((n_wp, 2), dtype=np.float64)
        for i, f in enumerate(fracs):
            r = horizon_dist * f
            ang_i = eff_ang * (0.55 + 0.45 * f)
            wps_ego[i, 0] = r * np.cos(ang_i)
            wps_ego[i, 1] = r * np.sin(ang_i)

        # Optional zero-shot imperfection / hallucination injection for safety ablation tests
        hallucinated = False
        if self.cfg.mock_hallucination_prob > 0.0 and float(self.rng.random()) < self.cfg.mock_hallucination_prob:
            hallucinated = True
            # Deliberately bias waypoints sideways toward the closer wall/obstacle
            bad_sign = -1.0 if left_m >= right_m else 1.0
            wps_ego[:, 1] += bad_sign * np.linspace(0.30, 0.95, n_wp)
            reason_extra = "SIMULATED_VLM_HALLUCINATION (wall-biased waypoint to test CBF-QP)"

        if self.cfg.mock_noise_std > 0.0:
            wps_ego += self.rng.normal(0.0, self.cfg.mock_noise_std, size=wps_ego.shape)
            wps_ego[:, 0] = np.clip(wps_ego[:, 0], 0.15, self.cfg.max_lookahead_m)
            wps_ego[:, 1] = np.clip(wps_ego[:, 1], -1.45, 1.45)

        # Target speed adapts gently to turn sharpness and front visual clearance
        turn_scale = max(0.45, 1.0 - 0.42 * abs(eff_ang))
        clr_scale = 1.0 if center_m > 1.6 else max(0.45, center_m / 1.6)
        tgt_speed = float(np.clip(self.cfg.default_speed * turn_scale * clr_scale, 0.35, 1.05))
        if is_final and dist_sg < 1.3:
            tgt_speed = min(tgt_speed, max(0.32, 0.65 * dist_sg))

        # Check mean RGB brightness just to confirm valid FPV frame was consumed
        mean_luma = float(np.mean(rgb_uint8)) / 255.0
        reasoning = (
            f"Subgoal '{subgoal_name}' ({dist_sg:.2f}m, {np.degrees(bearing_ego):+.0f}deg); "
            f"{reason_extra} [FPV luma={mean_luma:.2f}]."
        )
        raw_json = json.dumps(
            {
                "semantic_action": sem_act,
                "waypoints_ego": np.round(wps_ego, 3).tolist(),
                "target_speed": round(tgt_speed, 2),
                "task_complete": False,
                "reasoning": reasoning,
                "hallucinated": hallucinated,
            }
        )
        return VLAAction(
            waypoints_ego=wps_ego,
            waypoints_world=ego_to_world_waypoints(pose_xyyaw, wps_ego),
            semantic_action=sem_act,
            target_speed=tgt_speed,
            subgoal_name=subgoal_name,
            task_complete=False,
            reasoning=reasoning,
            parse_ok=True,
            raw_response=raw_json,
        )

    def _plan_remote_api(
        self,
        instruction: str,
        rgb_uint8: np.ndarray,
        pose_xyyaw: np.ndarray,
        v_act: float,
        active_lm: Optional[SemanticLandmark],
        depth_summary: Dict[str, float],
        history_desc: Optional[str] = None,
    ) -> VLAAction:
        """Query remote RTX 4090 Qwen2.5-VL-7B OpenAI-compatible HTTP endpoint."""
        import requests

        subgoal_name = active_lm.name if active_lm is not None else ""
        subgoal_desc = format_subgoal_desc(pose_xyyaw, active_lm)

        # Keep prompt schema 1-to-1 identical with collect_expert_data.py (Route A subgoal + motion memory)
        sys_p, usr_p = build_vla_prompts(
            instruction=instruction,
            pose_xyyaw=pose_xyyaw,
            v_act=v_act,
            goal_xy=self.goal_xy,
            subgoal_desc=subgoal_desc,
            depth_summary=depth_summary,
            num_waypoints=self.cfg.num_waypoints,
            history_desc=history_desc,
        )
        img_b64 = encode_rgb_to_base64_jpeg(rgb_uint8)
        payload = {
            "model": self.cfg.model_name,
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
            "messages": [
                {"role": "system", "content": sys_p},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                        {"type": "text", "text": usr_p},
                    ],
                },
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"

        try:
            resp = requests.post(self.cfg.api_url, json=payload, headers=headers, timeout=self.cfg.timeout_s)
            resp.raise_for_status()
            data = resp.json()
            raw_text = str(data["choices"][0]["message"]["content"])
            return parse_vla_json_response(raw_text, pose_xyyaw, self.cfg, subgoal_name=subgoal_name)
        except Exception as exc:
            return parse_vla_json_response(
                f"API_ERROR: {exc}",
                pose_xyyaw,
                self.cfg,
                subgoal_name=subgoal_name,
            )

    def warmup(self) -> None:
        """Eagerly load heavy local weights before entering real-time async control loops."""
        if self.cfg.backend.lower().strip() == "local_hf":
            self._ensure_local_hf_loaded()

    def _ensure_local_hf_loaded(self) -> None:
        if self._hf_model is not None and self._hf_processor is not None:
            return
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        print(f"[VLA local_hf] Loading {self.cfg.model_name} in bfloat16 ...")
        self._hf_processor = AutoProcessor.from_pretrained(self.cfg.model_name)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.cfg.model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        if self.cfg.lora_path:
            from peft import PeftModel

            print(f"[VLA local_hf] Attaching and merging LoRA adapter: {self.cfg.lora_path}")
            model = PeftModel.from_pretrained(model, self.cfg.lora_path)
            model = model.merge_and_unload()
        model.eval()
        self._hf_model = model

    def _plan_local_hf(
        self,
        instruction: str,
        rgb_uint8: np.ndarray,
        pose_xyyaw: np.ndarray,
        v_act: float,
        active_lm: Optional[SemanticLandmark],
        depth_summary: Dict[str, float],
        history_desc: Optional[str] = None,
    ) -> VLAAction:
        """Run Qwen2.5-VL-7B (+ optional M4-3 LoRA) directly in-process on RTX 4090."""
        import torch

        self._ensure_local_hf_loaded()
        subgoal_name = active_lm.name if active_lm is not None else ""
        subgoal_desc = format_subgoal_desc(pose_xyyaw, active_lm)

        # Keep prompt schema 1-to-1 identical with collect_expert_data.py (Route A subgoal + motion memory)
        sys_p, usr_p = build_vla_prompts(
            instruction=instruction,
            pose_xyyaw=pose_xyyaw,
            v_act=v_act,
            goal_xy=self.goal_xy,
            subgoal_desc=subgoal_desc,
            depth_summary=depth_summary,
            num_waypoints=self.cfg.num_waypoints,
            history_desc=history_desc,
        )
        pil_img = Image.fromarray(np.asarray(rgb_uint8, dtype=np.uint8), mode="RGB")
        messages = [
            {"role": "system", "content": [{"type": "text", "text": sys_p}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": usr_p},
                ],
            },
        ]
        prompt_text = self._hf_processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._hf_processor(text=[prompt_text], images=[pil_img], return_tensors="pt").to(
            self._hf_model.device
        )
        with torch.inference_mode():
            gen_ids = self._hf_model.generate(
                **inputs,
                max_new_tokens=self.cfg.max_tokens,
                do_sample=self.cfg.temperature > 1e-3,
                temperature=max(self.cfg.temperature, 1e-3),
            )
        trimmed = gen_ids[:, inputs.input_ids.shape[1] :]
        raw_text = self._hf_processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        return parse_vla_json_response(raw_text, pose_xyyaw, self.cfg, subgoal_name=subgoal_name)
