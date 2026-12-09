# SPDX-FileCopyrightText: Copyright (c) 2016 Project Chrono Development Team
# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Flat-grid SCM port for a straight cylindrical wheel (SI units).

Contact equations follow SCMTerrain.cpp::ComputeInternalForces. See
assets/LICENSE_CHRONO and sources.json. The side deposition rule is a
user-requested replacement for Chrono's erosion/bulldozing algorithm.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).with_name("assets")
TIRE = json.loads((ASSETS / "Polaris_RigidTire.json").read_text())
WHEEL = json.loads((ASSETS / "Polaris_Wheel.json").read_text())


@dataclass
class SoilParameters:
    """LETE sand from Chrono's local WheelTestRig demo."""

    kphi: float = 5.301e6
    kc: float = 1.02e5
    n: float = 0.793
    cohesion: float = 1.3e3
    friction_deg: float = 31.1
    shear_length: float = 0.012
    elastic: float = 2e8
    damping: float = 3e4


def inverse_width(points):
    """Return L/(2A) of the convex hull, exactly the SCM patch definition."""
    pts = sorted(set(map(tuple, points)))
    if len(pts) < 3:
        return 0.0

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = np.asarray(lower[:-1] + upper[:-1])
    nxt = np.roll(hull, -1, axis=0)
    area = abs(np.sum(hull[:, 0] * nxt[:, 1] - hull[:, 1] * nxt[:, 0])) / 2
    return np.linalg.norm(nxt - hull, axis=1).sum() / (2 * area) if area >= 1e-6 else 0.0


def contact_update(p, sinkage, plastic, yield_pressure, shear, velocity, oob, dt):
    """Vectorized original Chrono update; caller filters negative elastic trials.

    Returns pressure [Pa], shear stress [Pa], plastic sinkage [m], yield
    pressure [Pa], accumulated shear [m]. Damping is deliberately NOT clamped:
    this follows the actual local Chrono source, including unloading behavior.
    """
    elastic = max(p.elastic, p.kphi)
    pressure = elastic * (sinkage - plastic)
    speed = np.linalg.norm(velocity[:, :2], axis=1)
    shear = shear + speed * dt
    loading = pressure > yield_pressure
    pressure = np.where(loading, (oob * p.kc + p.kphi) * np.maximum(sinkage, 0) ** p.n, pressure)
    yield_pressure = np.where(loading, pressure, yield_pressure)
    plastic = np.where(loading, sinkage - pressure / elastic, plastic)
    pressure = pressure - velocity[:, 2] * p.damping
    tau = (p.cohesion + pressure * np.tan(np.deg2rad(p.friction_deg))) * (-np.expm1(-shear / p.shear_length))
    return pressure, tau, plastic, yield_pressure, shear


class SoilGrid:
    """One deformable 10 x 1 m triangle grid with nodal SCM history."""

    def __init__(self, spacing=0.05, length=10.0, width=1.0, bulldozing=True):
        self.p = SoilParameters()
        self.spacing = spacing
        self.bulldozing = bulldozing
        nx, ny = round(length / spacing) + 1, round(width / spacing) + 1
        self.x, self.y = np.meshgrid(
            np.linspace(-length / 2, length / 2, nx), np.linspace(-width / 2, width / 2, ny), indexing="ij"
        )
        self.shape = self.x.shape
        self.level = np.zeros(self.shape)
        self.initial = np.zeros(self.shape)
        self.plastic = np.zeros(self.shape)
        self.yield_pressure = np.zeros(self.shape)
        self.shear = np.zeros(self.shape)
        self.pressure = np.zeros(self.shape)
        a = (np.arange(nx - 1)[:, None] * ny + np.arange(ny - 1)).ravel()
        self.triangles = np.vstack(
            [np.column_stack([a, a + ny, a + ny + 1]), np.column_stack([a, a + ny + 1, a + 1])]
        ).astype(np.int32)
        # Exact integral weights of this piecewise-linear mesh (area / 3 per vertex).
        self.weights = np.bincount(
            self.triangles.ravel(), weights=np.full(self.triangles.size, spacing**2 / 6), minlength=nx * ny
        ).reshape(self.shape)
        self.displaced_volume = 0.0
        self.deposited_volume = 0.0
        self.contact_count = 0

    def points(self):
        return np.stack([self.x, self.y, self.level], axis=-1).reshape(-1, 3).astype(np.float32)

    def patch_widths(self, hits):
        """Four-neighbor flood fill followed by each patch's convex hull."""
        remaining = set(map(tuple, np.argwhere(hits)))
        values = np.zeros(self.shape)
        while remaining:
            queue = [remaining.pop()]
            patch = []
            while queue:
                i, j = queue.pop()
                patch.append((i, j))
                for neighbor in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        queue.append(neighbor)
            ix, iy = np.asarray(patch).T
            values[ix, iy] = inverse_width(np.column_stack([self.x[ix, iy], self.y[ix, iy]]))
        return values

    def force(self, position, velocity, dt):
        """Return world force/torque [N, N m] on a Y-axis cylindrical wheel.

        Ray segments match Chrono: [old level - .4, old level + .1].
        This geometry is the exact cylinder selected by Polaris_RigidTire.json,
        not its visualization mesh. The rig constrains lateral/tilt motion.
        """
        radius, width = TIRE["Radius"], TIRE["Width"]
        dx = self.x - position[0]
        footprint = (abs(dx) < radius) & (abs(self.y - position[1]) <= width / 2)
        bottom = position[2] - np.sqrt(np.maximum(radius**2 - dx**2, 0))
        hits = footprint & (bottom <= self.level + 0.1) & (bottom >= self.level - 0.4)
        self.pressure.fill(0)
        self.contact_count = int(hits.sum())
        if not hits.any():
            return np.zeros(6)
        oob = self.patch_widths(hits)
        sinkage = self.initial - bottom
        active = hits & ((sinkage - self.plastic) >= 0)
        if not active.any():
            return np.zeros(6)
        # Chrono uses the OLD grid point (not the ray hit) for speed and moment arm.
        points = np.column_stack([self.x[active], self.y[active], self.level[active]])
        arm = points - position
        speed = velocity[:3] + np.cross(velocity[3:], arm)
        pressure, tau, plastic, yp, shear = contact_update(
            self.p,
            sinkage[active],
            self.plastic[active],
            self.yield_pressure[active],
            self.shear[active],
            speed,
            oob[active],
            dt,
        )
        tangent = -speed.copy()
        tangent[:, 2] = 0
        norm = np.linalg.norm(tangent, axis=1)
        tangent /= np.maximum(norm[:, None], 1e-30)
        forces = tangent * tau[:, None]
        forces[:, 2] += pressure
        forces *= self.spacing**2  # Chrono uses delta^2 also for perimeter nodes.
        result = np.r_[forces.sum(axis=0), np.cross(arm, forces).sum(axis=0)]
        self.plastic[active], self.yield_pressure[active], self.shear[active] = plastic, yp, shear
        self.pressure[active] = pressure
        old = self.level.copy()
        self.level[active] = bottom[active]
        if self.bulldozing:
            # Match the *visible grid volume*, with equal height at each side node.
            # Signed increments retract deposition on elastic rebound and prevent
            # double counting when the wheel dwells or revisits an existing rut.
            row_volume = ((old - self.level) * self.weights).sum(axis=1)
            for i in np.flatnonzero(abs(row_volume) > 1e-18):
                left = np.flatnonzero(self.y[i] < position[1] - width / 2)[-3:]
                right = np.flatnonzero(self.y[i] > position[1] + width / 2)[:3]
                if len(left) != 3 or len(right) != 3:
                    raise RuntimeError("Wheel is too close to the lateral soil boundary")
                for side in (left, right):
                    height = row_volume[i] / (2 * self.weights[i, side].sum())
                    self.level[i, side] += height
                    self.initial[i, side] += height
                self.displaced_volume += row_volume[i]
                self.deposited_volume += row_volume[i]
        return result

    def volume_error(self):
        """Signed volume of the actual mesh relative to its original plane [m^3]."""
        return float(np.sum(self.level * self.weights))


def load_obj(path):
    """Read Chrono's OBJ positions/faces without an additional dependency."""
    vertices, triangles = [], []
    for line in path.read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "v":
            vertices.append([float(v) for v in fields[1:4]])
        elif fields[0] == "f":
            face = [int(v.split("/")[0]) - 1 for v in fields[1:]]
            triangles.extend([[face[0], face[k], face[k + 1]] for k in range(1, len(face) - 1)])
    return np.asarray(vertices, dtype=np.float32), np.asarray(triangles, dtype=np.int32).ravel()
