# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Map axisymmetric wheel temperature queries onto the original rover meshes."""

import numpy as np
import warp as wp

from .rover_asset import WHEEL_NAMES
from .temperature_palette import wheel_heat_colors


class WheelTemperatureView:
    """Render wheel meshes using public viewer mesh/instance APIs."""

    def __init__(self, parts, geometry, wheels, device, resolution):
        self.wheels = wheels
        self.meshes = []
        self.transforms = [wp.empty(1, dtype=wp.transform, device=device) for _ in wheels]
        self.scales = wp.array([wp.vec3(1.0)], dtype=wp.vec3, device=device)
        self.colors = wp.array([wp.vec3(1.0)], dtype=wp.vec3, device=device)
        self.materials = wp.array([wp.vec4(1.0, 0.0, 0.0, 1.0)], dtype=wp.vec4, device=device)
        for part, (name, vertices, indices, _) in enumerate(parts):
            if name not in WHEEL_NAMES:
                continue
            slot = WHEEL_NAMES.index(name)
            center, radius, width = geometry[slot]
            local = vertices - center
            radial = np.linalg.norm(local[:, [0, 2]], axis=1) / radius
            # Both left and right wheels have their contact disk facing chassis.
            axial = np.sign(center[1]) * local[:, 1] / width + 0.5
            uv = np.clip(np.column_stack([radial, axial]), 0, 1)
            uv = (uv * (resolution - 1) + 0.5) / resolution
            self.meshes.append(
                (
                    slot,
                    f"/wheel_temperature/part_{part}",
                    wp.array(local, dtype=wp.vec3, device=device),
                    wp.array(indices, dtype=wp.int32, device=device),
                    wp.array(uv, dtype=wp.vec2, device=device),
                )
            )
        self.texture_key = None
        self.textures = None

    def render(self, viewer, state, spatial, mode, uniform_values, center, half_range):
        use_spatial = mode == "steady" and spatial.ready
        key = (
            use_spatial,
            mode,
            tuple(spatial.gear_temperature) if use_spatial else tuple(uniform_values),
            center,
            half_range,
        )
        if key != self.texture_key:
            if use_spatial:
                self.textures = [spatial.texture(i, center, half_range) for i in range(4)]
            elif mode == "steady":
                # Pending sampling is not a uniform physical temperature field.
                self.textures = [np.full((2, 2, 3), 255, dtype=np.uint8) for _ in range(4)]
            else:
                colors = wheel_heat_colors(uniform_values, center, half_range)
                self.textures = [np.full((2, 2, 3), np.rint(c * 255), dtype=np.uint8) for c in colors]
            self.texture_key = key
        for slot, body in enumerate(self.wheels):
            wp.copy(self.transforms[slot], state.body_q, src_offset=body, count=1)
        for slot, name, points, indices, uv in self.meshes:
            viewer.log_mesh(
                name,
                points,
                indices,
                uvs=uv,
                texture=self.textures[slot],
                hidden=True,
                color=(1.0, 1.0, 1.0),
                roughness=1.0,
            )
            viewer.log_instances(
                name + "/instance", name, self.transforms[slot], self.scales, self.colors, self.materials
            )
