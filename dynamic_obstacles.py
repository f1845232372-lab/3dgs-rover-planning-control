"""V3: 4D spatiotemporal moving obstacles represented as dynamic 3D Gaussian clusters.

Models autonomous mobile warehouse agents / pedestrians patrolling smoothly back and
forth along corridor segments with exact analytical position `p(t)` and velocity `v(t)`.
Provides:
1. Live 3DGS Gaussian cluster coordinates for real-time FPV RGB/Depth rendering.
2. 2D circular collision ellipses for ground-truth clearance & CBF-QP safety checks.
3. Constant-velocity future trajectory prediction `(M, H, 2)` for GPU-parallel MPPI.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from scipy.spatial import cKDTree

from gaussian_scene import ObstacleEllipses2D


@dataclass
class MovingObstacleSpec:
    """Smooth sinusoidal back-and-forth patrol obstacle along segment p_start <-> p_end."""

    p_start: Tuple[float, float]
    p_end: Tuple[float, float]
    radius: float = 0.22
    height: float = 0.82
    period: float = 8.0             # Full round-trip patrol period (seconds)
    phase: float = 0.0              # Initial phase in radians
    color: Tuple[float, float, float] = (0.10, 0.78, 0.86)
    name: str = "AGV"

    def state_at(self, t: float) -> Tuple[np.ndarray, np.ndarray]:
        """Return exact 2D center `(2,)` and velocity `(2,)` at time `t`."""
        p0 = np.asarray(self.p_start, dtype=np.float64)
        p1 = np.asarray(self.p_end, dtype=np.float64)
        mid = 0.5 * (p0 + p1)
        half = 0.5 * (p1 - p0)
        omega = 2.0 * np.pi / max(self.period, 1e-3)
        arg = omega * t + self.phase
        pos = mid + half * np.sin(arg)
        vel = half * (omega * np.cos(arg))
        return pos, vel


class MovingObstacleManager:
    """Manages a set of 4D moving obstacles across 3DGS rendering, 2D collision, and MPPI."""

    def __init__(self, specs: List[MovingObstacleSpec]) -> None:
        self.specs = list(specs)
        # Prebuild local 3D Gaussian template (a 2-ring striped cylindrical pillar per obstacle)
        self._local_offsets: List[np.ndarray] = []
        self._local_sigma3: List[np.ndarray] = []
        self._local_opac: List[np.ndarray] = []
        self._local_cols: List[np.ndarray] = []

        for sp in self.specs:
            offs = []
            cols = []
            sigmas = []
            opacs = []
            base_c = np.asarray(sp.color, dtype=np.float32)
            stripe_c = np.clip(base_c * 0.35 + np.array([0.65, 0.65, 0.10], dtype=np.float32), 0.0, 1.0)
            z_levels = np.linspace(0.14, sp.height - 0.08, 4)
            ring_r = max(0.06, sp.radius * 0.62)
            for li, zv in enumerate(z_levels):
                for ai in range(4):
                    ang = ai * 0.5 * np.pi + (0.25 * np.pi if li % 2 == 1 else 0.0)
                    offs.append([ring_r * np.cos(ang), ring_r * np.sin(ang), float(zv)])
                    s_xy = sp.radius * 0.48
                    s_z = (sp.height / 4.0) * 0.62
                    sigmas.append(np.diag([s_xy * s_xy, s_xy * s_xy, s_z * s_z]).astype(np.float32))
                    opacs.append(0.95)
                    cols.append(stripe_c if li == 2 else base_c)
            # Top beacon splat
            offs.append([0.0, 0.0, sp.height])
            sigmas.append(np.diag([(sp.radius * 0.55) ** 2, (sp.radius * 0.55) ** 2, 0.06 ** 2]).astype(np.float32))
            opacs.append(0.96)
            cols.append(np.array([0.98, 0.85, 0.12], dtype=np.float32))

            self._local_offsets.append(np.asarray(offs, dtype=np.float32))
            self._local_sigma3.append(np.asarray(sigmas, dtype=np.float32))
            self._local_opac.append(np.asarray(opacs, dtype=np.float32))
            self._local_cols.append(np.asarray(cols, dtype=np.float32))

    @property
    def count(self) -> int:
        return len(self.specs)

    def states_at(self, t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(centers (M, 2), velocities (M, 2), radii (M,))` at time `t`."""
        if not self.specs:
            return (
                np.empty((0, 2), dtype=np.float64),
                np.empty((0, 2), dtype=np.float64),
                np.empty((0,), dtype=np.float64),
            )
        centers = np.zeros((len(self.specs), 2), dtype=np.float64)
        vels = np.zeros((len(self.specs), 2), dtype=np.float64)
        radii = np.zeros((len(self.specs),), dtype=np.float64)
        for i, sp in enumerate(self.specs):
            p, v = sp.state_at(t)
            centers[i] = p
            vels[i] = v
            radii[i] = sp.radius
        return centers, vels, radii

    def gaussian_splats_at(
        self, t: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return world-space `(means, sigma3, opacities, colors)` float32 arrays at time `t`."""
        if not self.specs:
            return (
                np.empty((0, 3), dtype=np.float32),
                np.empty((0, 3, 3), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0, 3), dtype=np.float32),
            )
        means_l = []
        for i, sp in enumerate(self.specs):
            p, _ = sp.state_at(t)
            shift = np.array([p[0], p[1], 0.0], dtype=np.float32)
            means_l.append(self._local_offsets[i] + shift[None, :])
        return (
            np.vstack(means_l),
            np.vstack(self._local_sigma3),
            np.concatenate(self._local_opac),
            np.vstack(self._local_cols),
        )

    def to_2d_obstacles(self, t: float) -> ObstacleEllipses2D:
        """Build circular 2D ObstacleEllipses2D snapshot at time `t` for clearance & CBF."""
        centers, _, radii = self.states_at(t)
        m = len(centers)
        if m == 0:
            return ObstacleEllipses2D(
                centers=np.empty((0, 2), dtype=np.float64),
                axes=np.empty((0, 2), dtype=np.float64),
                rot_mats=np.empty((0, 2, 2), dtype=np.float64),
                opacities=np.empty((0,), dtype=np.float64),
                colors=np.empty((0, 3), dtype=np.float64),
                bound_radii=np.empty((0,), dtype=np.float64),
                kdtree=None,
            )
        axes = np.column_stack([radii, radii])
        rot_mats = np.broadcast_to(np.eye(2, dtype=np.float64), (m, 2, 2)).copy()
        opac = np.full(m, 0.95, dtype=np.float64)
        cols = np.asarray([sp.color for sp in self.specs], dtype=np.float64)
        return ObstacleEllipses2D(
            centers=centers,
            axes=axes,
            rot_mats=rot_mats,
            opacities=opac,
            colors=cols,
            bound_radii=radii.copy(),
            kdtree=cKDTree(centers),
        )


def create_warehouse_moving_obstacles() -> MovingObstacleManager:
    """Create 3 patrolling warehouse mobile agents that cross open stretches of the rover route.

    Timed and positioned to trigger genuine dynamic crossing/yielding encounters without
    blocking the 1.2 m narrow gantry doorways.
    """
    specs = [
        # 1. Crosses lower-middle corridor shortly after rover clears Gate #1
        MovingObstacleSpec(
            p_start=(5.6, 0.85),
            p_end=(5.6, 2.75),
            radius=0.22,
            height=0.80,
            period=7.5,
            phase=0.35,
            color=(0.08, 0.78, 0.88),  # bright cyan AGV
            name="AGV-1",
        ),
        # 2. Patrols vertically across the wide lower-right corridor after the hairpin turn
        MovingObstacleSpec(
            p_start=(8.55, 0.85),
            p_end=(8.55, 2.85),
            radius=0.22,
            height=0.80,
            period=7.6,
            phase=0.85,
            color=(0.92, 0.22, 0.76),  # magenta AGV
            name="AGV-2",
        ),
        # 3. Crosses the final stretch after Gate #2 on the sprint to Goal
        MovingObstacleSpec(
            p_start=(11.35, 6.35),
            p_end=(11.35, 8.85),
            radius=0.22,
            height=0.80,
            period=7.2,
            phase=0.60,
            color=(0.98, 0.62, 0.08),  # amber AGV
            name="AGV-3",
        ),
    ]
    return MovingObstacleManager(specs)


def create_courtyard_moving_obstacles() -> MovingObstacleManager:
    """Create 2 patrolling agents for the simpler courtyard test scene."""
    specs = [
        MovingObstacleSpec(
            p_start=(4.5, 2.2),
            p_end=(4.5, 5.2),
            radius=0.22,
            height=0.80,
            period=7.2,
            phase=0.2,
            color=(0.08, 0.78, 0.88),
            name="AGV-1",
        ),
        MovingObstacleSpec(
            p_start=(7.6, 4.2),
            p_end=(9.6, 6.2),
            radius=0.22,
            height=0.80,
            period=6.5,
            phase=1.5,
            color=(0.92, 0.22, 0.76),
            name="AGV-2",
        ),
    ]
    return MovingObstacleManager(specs)
