"""Industrial-grade async fast-slow VLA runtime, delayed-action re-anchoring, and Watchdog.

Provides hardware-agnostic contracts shared across simulation and future ROS 2 / real-robot
deployments (`SensorFrame -> AsyncSlowPlanner -> FastController -> Twist(v, omega)`):
1. `SensorFrame`: Immutable snapshot sent from fast loop (25~90 Hz) to slow VLA (0.5~2 Hz).
2. `reanchor_delayed_action`: Projects delayed world-frame VLA waypoints back into the rover's
   *current* body frame and drops already-passed waypoints so network/model latency never pulls
   the rover backward toward a stale request pose.
3. `AsyncSlowPlanner`: Runs `VLAPlanner` in `"sync"`, `"sim_delayed"` (deterministic latency +
   outage injection for reproducible stress tests), or `"threaded"` (non-blocking background
   worker thread) mode with a 3-state Fail-Safe Watchdog (`HEALTHY`, `STALE_DEGRADED`,
   `FAILED_SAFE_STOP`) that automatically recovers when valid plans resume.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from planner import ReferenceTrajectory
from vla_planner import VLAAction, VLAPlanner, ego_to_world_waypoints, world_to_ego_waypoints


class WatchdogStatus:
    """3-state industrial fail-safe health status for the slow-system VLA planner."""

    HEALTHY = "HEALTHY"
    STALE_DEGRADED = "STALE_DEGRADED"
    FAILED_SAFE_STOP = "FAILED_SAFE_STOP"


@dataclass
class SensorFrame:
    """Hardware-agnostic perception & state frame emitted by the fast loop."""

    timestamp_s: float
    pose_belief: np.ndarray                 # (3,) [x, y, yaw] in world frame
    v_act: float
    omega_act: float
    rgb_uint8: np.ndarray                   # (H, W, 3) uint8 RGB image for VLM/VLA
    depth_frame: Optional[np.ndarray] = None
    hit_alpha: Optional[np.ndarray] = None


@dataclass
class WatchdogConfig:
    """Thresholds governing slow-system staleness degradation and safe-stop."""

    stale_warn_s: float = 1.5               # Enter STALE_DEGRADED after this age (s)
    hard_timeout_s: float = 3.2             # Enter FAILED_SAFE_STOP after this age (s)
    max_consecutive_failures: int = 4       # Consecutive drops/parse failures -> safe-stop
    degraded_speed_cap: float = 0.35        # Speed ceiling while STALE_DEGRADED (m/s)


@dataclass
class AsyncRuntimeConfig:
    """Execution mode and fault-injection knobs for `AsyncSlowPlanner`."""

    mode: str = "sync"                                        # "sync" | "threaded" | "sim_delayed"
    slow_period_s: float = 0.64                               # Nominal request cadence (s)
    sim_latency_s: float = 0.0                                # Artificial inference latency (sim_delayed)
    sim_drop_prob: float = 0.0                                # Random request drop probability [0, 1]
    sim_outage_window: Optional[Tuple[float, float]] = None   # (t0, t1) outage window simulating freeze
    watchdog: WatchdogConfig = field(default_factory=WatchdogConfig)
    seed: int = 42


@dataclass
class SlowSystemStats:
    """Telemetry collected by `AsyncSlowPlanner` over an episode."""

    requests_submitted: int = 0
    responses_received: int = 0
    dropped_outage: int = 0
    parse_failures: int = 0
    reanchored_count: int = 0
    degraded_steps: int = 0
    estop_steps: int = 0
    latencies_ms: List[float] = field(default_factory=list)


def reanchor_delayed_action(
    action: VLAAction,
    pose_now: np.ndarray,
    min_forward_m: float = 0.12,
) -> VLAAction:
    """Re-anchor world-frame waypoints from a delayed VLA response into `pose_now`.

    Drops waypoints that the rover has already passed (`ego_x < min_forward_m`) so delayed
    plans never command the rover to reverse toward its old request location.
    """
    pose = np.asarray(pose_now, dtype=np.float64)
    if action.task_complete or action.semantic_action == "STOP":
        ego_hold = np.array([[0.05, 0.0], [0.10, 0.0]], dtype=np.float64)
        return VLAAction(
            waypoints_ego=ego_hold,
            waypoints_world=ego_to_world_waypoints(pose, ego_hold),
            semantic_action=action.semantic_action,
            target_speed=0.0,
            subgoal_name=action.subgoal_name,
            task_complete=action.task_complete,
            reasoning=action.reasoning,
            latency_ms=action.latency_ms,
            parse_ok=action.parse_ok,
            raw_response=action.raw_response,
        )

    wps_world = np.asarray(action.waypoints_world, dtype=np.float64).reshape(-1, 2)
    if len(wps_world) == 0:
        ego_fb = np.array([[0.20, 0.0], [0.35, 0.0]], dtype=np.float64)
        return VLAAction(
            waypoints_ego=ego_fb,
            waypoints_world=ego_to_world_waypoints(pose, ego_fb),
            semantic_action="YIELD",
            target_speed=min(action.target_speed, 0.25),
            subgoal_name=action.subgoal_name,
            task_complete=False,
            reasoning=action.reasoning + " [reanchor: empty->hold]",
            latency_ms=action.latency_ms,
            parse_ok=action.parse_ok,
            raw_response=action.raw_response,
        )

    ego_now = world_to_ego_waypoints(pose, wps_world)
    keep_ahead = ego_now[:, 0] >= float(min_forward_m)

    if np.any(keep_ahead):
        new_world = wps_world[keep_ahead].copy()
        new_ego = ego_now[keep_ahead].copy()
        tag = ""
    else:
        # All delayed points are behind or barely ahead: keep farthest non-behind waypoint if meaningful,
        # otherwise emit a short forward hold so delayed plans never pull the rover backward.
        non_behind = np.where(ego_now[:, 0] >= 0.0)[0]
        if len(non_behind) > 0:
            dists = np.linalg.norm(wps_world[non_behind] - pose[:2], axis=1)
            pick_local = int(np.argmax(dists))
            far_idx = int(non_behind[pick_local])
            if float(dists[pick_local]) > 0.20:
                new_world = wps_world[far_idx : far_idx + 1].copy()
                new_ego = ego_now[far_idx : far_idx + 1].copy()
                tag = " [reanchor: kept farthest]"
            else:
                new_ego = np.array([[0.18, 0.0], [0.32, 0.0]], dtype=np.float64)
                new_world = ego_to_world_waypoints(pose, new_ego)
                tag = " [reanchor: passed->hold]"
        else:
            new_ego = np.array([[0.18, 0.0], [0.32, 0.0]], dtype=np.float64)
            new_world = ego_to_world_waypoints(pose, new_ego)
            tag = " [reanchor: passed->hold]"

    return VLAAction(
        waypoints_ego=new_ego,
        waypoints_world=new_world,
        semantic_action=action.semantic_action,
        target_speed=action.target_speed,
        subgoal_name=action.subgoal_name,
        task_complete=action.task_complete,
        reasoning=action.reasoning + tag,
        latency_ms=action.latency_ms,
        parse_ok=action.parse_ok,
        raw_response=action.raw_response,
    )


def build_watchdog_override_trajectory(
    pose_now: np.ndarray,
    v_act: float,
    status: str,
    current_traj: Optional[ReferenceTrajectory],
    dt: float = 0.04,
    degraded_speed_cap: float = 0.35,
) -> Optional[ReferenceTrajectory]:
    """Apply Watchdog safety overrides without disabling fast-system CBF-QP dodging.

    - `HEALTHY`: returns `current_traj` unchanged.
    - `STALE_DEGRADED`: caps linear and angular reference speeds cleanly to `degraded_speed_cap`.
    - `FAILED_SAFE_STOP`: emits a smooth zero-velocity hold trajectory at `pose_now`.
    """
    if status == WatchdogStatus.HEALTHY:
        return current_traj

    if status == WatchdogStatus.STALE_DEGRADED and current_traj is not None:
        v_orig = current_traj.v
        cap = float(max(0.0, degraded_speed_cap))
        scale = np.where(np.abs(v_orig) > cap, cap / np.maximum(np.abs(v_orig), 1e-6), 1.0)
        return ReferenceTrajectory(
            t=current_traj.t,
            x=current_traj.x,
            y=current_traj.y,
            theta=current_traj.theta,
            v=v_orig * scale,
            omega=current_traj.omega * scale,
            kappa=current_traj.kappa,
        )

    # FAILED_SAFE_STOP: smooth zero-velocity hold at current pose (CBF-QP still steers away from AGVs)
    n_hold = 40
    t_u = np.arange(n_hold, dtype=np.float64) * dt
    x0, y0, yaw0 = float(pose_now[0]), float(pose_now[1]), float(pose_now[2])
    return ReferenceTrajectory(
        t=t_u,
        x=np.full(n_hold, x0, dtype=np.float64),
        y=np.full(n_hold, y0, dtype=np.float64),
        theta=np.full(n_hold, yaw0, dtype=np.float64),
        v=np.zeros(n_hold, dtype=np.float64),
        omega=np.zeros(n_hold, dtype=np.float64),
        kappa=np.zeros(n_hold, dtype=np.float64),
    )


class AsyncSlowPlanner:
    """Coordinates slow-system `VLAPlanner` requests with non-blocking execution & Watchdog."""

    def __init__(self, vla: VLAPlanner, cfg: Optional[AsyncRuntimeConfig] = None) -> None:
        self.vla = vla
        self.cfg = cfg if cfg is not None else AsyncRuntimeConfig()
        mode = self.cfg.mode.lower().strip()
        if mode not in ("sync", "threaded", "sim_delayed"):
            raise ValueError(f"Unsupported async mode: {self.cfg.mode!r}")
        self.mode = mode
        self.rng = np.random.default_rng(self.cfg.seed)
        self.stats = SlowSystemStats()

        # Scheduling & Watchdog state
        self._last_submit_t: Optional[float] = None
        self._last_good_plan_t: Optional[float] = None
        self._consecutive_failures: int = 0
        self._current_status: str = WatchdogStatus.HEALTHY

        # Deterministic delayed buffer (mode="sim_delayed")
        self._pending_sim: Optional[Tuple[float, VLAAction]] = None

        # Background worker thread state (mode="threaded")
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread_busy: bool = False
        self._thread_result: Optional[Tuple[float, VLAAction]] = None
        self._thread_error: Optional[str] = None
        self._worker_thread: Optional[threading.Thread] = None

    @property
    def watchdog_status(self) -> str:
        return self._current_status

    def _in_outage(self, t_s: float) -> bool:
        win = self.cfg.sim_outage_window
        if win is None:
            return False
        return float(win[0]) <= t_s <= float(win[1])

    def _should_drop(self, t_s: float) -> bool:
        if self._in_outage(t_s):
            return True
        if self.cfg.sim_drop_prob > 0.0 and float(self.rng.random()) < self.cfg.sim_drop_prob:
            return True
        return False

    def _due_for_submit(self, t_s: float) -> bool:
        if self._last_submit_t is None:
            return True
        return (t_s - self._last_submit_t) >= (self.cfg.slow_period_s - 1e-6)

    def needs_vlm_frame(self, t_s: float) -> bool:
        """Return True iff calling `step()` at `t_s` can actually submit a new VLM request.

        Allows fast-loop callers to skip expensive high-resolution RGB rendering on non-submit ticks.
        """
        if not self._due_for_submit(t_s) or self._in_outage(t_s):
            return False
        if self.mode == "sync":
            return True
        if self.mode == "sim_delayed":
            if self._pending_sim is None:
                return True
            deliver_t, _ = self._pending_sim
            return t_s >= deliver_t - 1e-9
        with self._lock:
            return (not self._thread_busy) or (self._thread_result is not None) or (self._thread_error is not None)

    def _record_good_action(self, action: VLAAction, t_now: float) -> None:
        self.stats.responses_received += 1
        self.stats.latencies_ms.append(float(action.latency_ms))
        self._consecutive_failures = 0
        self._last_good_plan_t = t_now

    def _record_failure(self, is_outage: bool = False) -> None:
        if is_outage:
            self.stats.dropped_outage += 1
        else:
            self.stats.parse_failures += 1
        self._consecutive_failures += 1

    def _evaluate_watchdog(self, t_now: float) -> str:
        wd = self.cfg.watchdog
        age = (t_now - self._last_good_plan_t) if self._last_good_plan_t is not None else 0.0

        if self._consecutive_failures >= wd.max_consecutive_failures or (
            self._last_good_plan_t is not None and age >= wd.hard_timeout_s
        ):
            status = WatchdogStatus.FAILED_SAFE_STOP
            self.stats.estop_steps += 1
        elif self._last_good_plan_t is not None and age >= wd.stale_warn_s:
            status = WatchdogStatus.STALE_DEGRADED
            self.stats.degraded_steps += 1
        else:
            status = WatchdogStatus.HEALTHY

        self._current_status = status
        return status

    def _threaded_worker(self, instruction: str, frame_copy: SensorFrame, t_req: float) -> None:
        try:
            action = self.vla.plan(
                instruction=instruction,
                rgb_uint8=frame_copy.rgb_uint8,
                pose_xyyaw=frame_copy.pose_belief,
                v_act=frame_copy.v_act,
                depth_frame=frame_copy.depth_frame,
                hit_alpha=frame_copy.hit_alpha,
            )
            if not self._stop_event.is_set():
                with self._lock:
                    self._thread_result = (t_req, action)
                    self._thread_busy = False
        except Exception as exc:
            if not self._stop_event.is_set():
                with self._lock:
                    self._thread_error = str(exc)
                    self._thread_busy = False

    def _step_sync(self, frame: SensorFrame, instruction: str) -> Optional[VLAAction]:
        t_s = float(frame.timestamp_s)
        if not self._due_for_submit(t_s):
            return None

        self._last_submit_t = t_s
        self.stats.requests_submitted += 1
        if self._should_drop(t_s):
            self._record_failure(is_outage=True)
            return None

        action = self.vla.plan(
            instruction=instruction,
            rgb_uint8=frame.rgb_uint8,
            pose_xyyaw=frame.pose_belief,
            v_act=frame.v_act,
            depth_frame=frame.depth_frame,
            hit_alpha=frame.hit_alpha,
        )
        if action.parse_ok:
            self._record_good_action(action, t_s)
            return action
        self._record_failure(is_outage=False)
        return None

    def _step_sim_delayed(self, frame: SensorFrame, instruction: str) -> Optional[VLAAction]:
        t_s = float(frame.timestamp_s)
        delivered: Optional[VLAAction] = None

        # 1. Check if an in-flight simulated response has arrived by t_s
        if self._pending_sim is not None:
            deliver_t, pending_action = self._pending_sim
            if t_s >= deliver_t - 1e-9:
                self._pending_sim = None
                if pending_action.parse_ok:
                    reanchored = reanchor_delayed_action(pending_action, frame.pose_belief)
                    if self.cfg.sim_latency_s > 1e-4:
                        reanchored.latency_ms = float(self.cfg.sim_latency_s * 1000.0)
                        self.stats.reanchored_count += 1
                    self._record_good_action(reanchored, t_s)
                    delivered = reanchored
                else:
                    self._record_failure(is_outage=False)

        # 2. Submit a new slow request when idle and cadence period has elapsed
        if self._pending_sim is None and self._due_for_submit(t_s):
            self._last_submit_t = t_s
            self.stats.requests_submitted += 1
            if self._should_drop(t_s):
                self._record_failure(is_outage=True)
            else:
                action = self.vla.plan(
                    instruction=instruction,
                    rgb_uint8=frame.rgb_uint8,
                    pose_xyyaw=frame.pose_belief,
                    v_act=frame.v_act,
                    depth_frame=frame.depth_frame,
                    hit_alpha=frame.hit_alpha,
                )
                deliver_t = t_s + max(0.0, float(self.cfg.sim_latency_s))
                if deliver_t <= t_s + 1e-9:
                    if action.parse_ok:
                        self._record_good_action(action, t_s)
                        delivered = action
                    else:
                        self._record_failure(is_outage=False)
                else:
                    self._pending_sim = (deliver_t, action)

        return delivered

    def _step_threaded(self, frame: SensorFrame, instruction: str) -> Optional[VLAAction]:
        t_s = float(frame.timestamp_s)
        delivered: Optional[VLAAction] = None

        # 1. Non-blocking poll for worker completion
        result_pair: Optional[Tuple[float, VLAAction]] = None
        err_msg: Optional[str] = None
        busy = False
        with self._lock:
            if self._thread_result is not None:
                result_pair = self._thread_result
                self._thread_result = None
            if self._thread_error is not None:
                err_msg = self._thread_error
                self._thread_error = None
            busy = self._thread_busy

        if err_msg is not None:
            self._record_failure(is_outage=True)
        elif result_pair is not None:
            _, raw_action = result_pair
            if raw_action.parse_ok:
                reanchored = reanchor_delayed_action(raw_action, frame.pose_belief)
                self.stats.reanchored_count += 1
                self._record_good_action(reanchored, t_s)
                delivered = reanchored
            else:
                self._record_failure(is_outage=False)

        # 2. Submit a new request if worker thread is idle and slow period elapsed
        if (not busy) and self._due_for_submit(t_s):
            self._last_submit_t = t_s
            self.stats.requests_submitted += 1
            if self._should_drop(t_s):
                self._record_failure(is_outage=True)
            else:
                frame_copy = SensorFrame(
                    timestamp_s=t_s,
                    pose_belief=frame.pose_belief.copy(),
                    v_act=float(frame.v_act),
                    omega_act=float(frame.omega_act),
                    rgb_uint8=frame.rgb_uint8.copy(),
                    depth_frame=frame.depth_frame.copy() if frame.depth_frame is not None else None,
                    hit_alpha=frame.hit_alpha.copy() if frame.hit_alpha is not None else None,
                )
                with self._lock:
                    self._thread_busy = True
                worker = threading.Thread(
                    target=self._threaded_worker,
                    args=(instruction, frame_copy, t_s),
                    daemon=True,
                )
                self._worker_thread = worker
                worker.start()

        return delivered

    def step(self, frame: SensorFrame, instruction: str) -> Tuple[Optional[VLAAction], str, bool]:
        """Advance the async coordinator by one fast tick.

        Returns:
            (new_action_or_None, watchdog_status, is_new_plan)
        """
        if self.mode == "sync":
            new_act = self._step_sync(frame, instruction)
        elif self.mode == "sim_delayed":
            new_act = self._step_sim_delayed(frame, instruction)
        else:
            new_act = self._step_threaded(frame, instruction)

        status = self._evaluate_watchdog(float(frame.timestamp_s))
        return new_act, status, (new_act is not None)

    def wait_for_inflight(self, timeout_s: float = 2.0) -> None:
        """Wait briefly for an active background thread to finish (useful in tests)."""
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=timeout_s)

    def close(self) -> None:
        """Cleanly terminate any in-flight worker thread."""
        self._stop_event.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=15.0)
        self._worker_thread = None
