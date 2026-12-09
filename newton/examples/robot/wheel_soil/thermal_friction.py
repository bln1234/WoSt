# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Conservative circumferential friction-heat mapping on actual tread faces."""

import numpy as np

from .rover_asset import WHEEL_NAMES

FRICTION_SECTORS = 32


class FrictionSurface:
    """Distribute material-sector powers over outward-facing tread triangles."""

    def __init__(self, points, triangles, parts=()):
        faces = np.asarray(points)[np.asarray(triangles).reshape(-1, 3)]
        centers = faces.mean(axis=1)
        cross = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
        areas = np.linalg.norm(cross, axis=1) * 0.5
        normals = cross / np.maximum(2 * areas[:, None], 1e-30)
        self.face_sector = np.full(len(faces), -1, dtype=np.int32)
        self.areas = np.zeros(4 * FRICTION_SECTORS)
        for wheel, name in enumerate(WHEEL_NAMES):
            meshes = [p[1] for p in parts if p[0] == name]
            if not meshes:
                continue
            vertices = np.concatenate(meshes)
            low, high = vertices.min(axis=0), vertices.max(axis=0)
            center = (low + high) * 0.5
            radius = max(high[0] - low[0], high[2] - low[2]) * 0.5
            local = centers - center
            radial = local.copy()
            radial[:, 1] = 0
            distance = np.linalg.norm(radial, axis=1)
            outward = np.sum(radial * normals, axis=1) / np.maximum(distance, 1e-30)
            # Exclude sidewalls, spokes and hub; retain the actual outer tread.
            mask = (
                (distance >= 0.85 * radius)
                & (distance <= 1.02 * radius)
                & (np.abs(local[:, 1]) <= (high[1] - low[1]) * 0.5 + 1e-4)
                & (outward > 0.3)
            )
            angle = np.mod(np.arctan2(local[:, 2], local[:, 0]) + np.pi, 2 * np.pi)
            sector = np.minimum((angle * FRICTION_SECTORS / (2 * np.pi)).astype(int), FRICTION_SECTORS - 1)
            self.face_sector[mask] = wheel * FRICTION_SECTORS + sector[mask]
        selected = self.face_sector >= 0
        np.add.at(self.areas, self.face_sector[selected], areas[selected])
        self.triangle_areas = areas

    def flux(self, power):
        """Return sector fluxes [W/m²], preserving each wheel's input power."""
        power = np.asarray(power, dtype=float).reshape(4, FRICTION_SECTORS)
        if not np.isfinite(power).all() or np.any(power < 0):
            raise ValueError("Friction sector powers must be finite and nonnegative")
        supplied = power.copy()
        for wheel in range(4):
            area = self.areas.reshape(4, FRICTION_SECTORS)[wheel]
            supported = np.flatnonzero(area > 0)
            if not len(supported):
                if supplied[wheel].sum() > 0:
                    raise ValueError(f"No actual tread faces for wheel {wheel}")
                continue
            # A coarse/irregular mesh may leave sectors empty. Transfer their
            # power to the nearest populated sector instead of discarding it.
            for sector in np.flatnonzero(area == 0):
                delta = np.abs(supported - sector)
                nearest = supported[np.argmin(np.minimum(delta, FRICTION_SECTORS - delta))]
                supplied[wheel, nearest] += supplied[wheel, sector]
                supplied[wheel, sector] = 0
        return np.divide(supplied.ravel(), self.areas, out=np.zeros_like(self.areas), where=self.areas > 0)
