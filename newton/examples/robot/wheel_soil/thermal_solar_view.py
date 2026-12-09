# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Display interpolated solar temperatures on every original rover mesh."""

import numpy as np
import warp as wp

from .rover_asset import WHEEL_NAMES
from .temperature_palette import wheel_heat_colors


class SolarTemperatureView:
    """Map vertex temperatures to a shared one-dimensional temperature ramp."""

    def __init__(self, parts, geometry, wheels, device, source_position=None):
        self.device = device
        self.source_position = None if source_position is None else np.asarray(source_position, dtype=float).copy()
        self.bodies = [*wheels, 0]
        self.meshes = []
        self._viewer = None
        self._color_key = None
        self._palette_key = None
        self._texture = None
        self._source_key = None
        self.transforms = [wp.empty(1, dtype=wp.transform, device=device) for _ in self.bodies]
        self.scales = wp.array([wp.vec3(1.0)], dtype=wp.vec3, device=device)
        self.colors = wp.array([wp.vec3(1.0)], dtype=wp.vec3, device=device)
        self.materials = wp.array([wp.vec4(1.0, 0.0, 0.0, 1.0)], dtype=wp.vec4, device=device)
        self.mesh_field_version = -1
        self.mesh_field_owner = None
        self.mesh_values = None
        # All parts of one rigid body use the same temperature texture and
        # transform. Batch their render geometry; do not weld vertices or alter
        # the calculation mesh. Wheels must remain separate rotating batches.
        groups = [[] for _ in self.bodies]
        for name, vertices, indices, _ in parts:
            slot = WHEEL_NAMES.index(name) if name in WHEEL_NAMES else 4
            groups[slot].append((vertices, indices))
        reference = []
        lengths = []
        for slot, group in enumerate(groups):
            if not group:
                continue
            vertices = np.concatenate([p[0] for p in group])
            offsets = np.r_[0, np.cumsum([len(p[0]) for p in group])]
            indices = np.concatenate([p[1].ravel() + offsets[i] for i, p in enumerate(group)]).astype(np.int32)
            origin = geometry[slot][0] if slot < 4 else np.array([0.0, 0.0, 0.75])
            local = (vertices - origin).astype(np.float32)
            # Positions and topology are static in each body's local frame.
            # Compute normals once rather than asking the viewer every update.
            triangles = indices.reshape(-1, 3)
            face_normals = np.cross(
                local[triangles[:, 1]] - local[triangles[:, 0]], local[triangles[:, 2]] - local[triangles[:, 0]]
            )
            normals = np.zeros_like(local)
            for corner in range(3):
                np.add.at(normals, triangles[:, corner], face_normals)
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
            reference.append(vertices)
            lengths.append(len(vertices))
            self.meshes.append(
                (
                    slot,
                    f"/solar_temperature/body_{slot}",
                    local,
                    wp.array(local, dtype=wp.vec3, device=device),
                    wp.array(indices, dtype=wp.int32, device=device),
                    wp.empty(len(local), dtype=wp.vec2, device=device),
                    wp.array(normals, dtype=wp.vec3, device=device),
                )
            )
        self.reference_points = np.concatenate(reference)
        self.point_offsets = np.r_[0, np.cumsum(lengths)]

    def render(self, viewer, state, spatial, center, half_range, uniform=None, transient=False):
        """Display material-attached mesh heat or the legacy solar field."""
        poses = state.body_q.numpy()
        spatial.color_limits = (center - half_range, center + half_range)
        chassis_rotation = wp.quat(*poses[0, 3:])
        if self._viewer is not viewer:
            self._viewer = viewer
            self._color_key = None
            self._source_key = None
        neutral = not spatial.ready and uniform is None and not transient
        palette_key = (center, half_range, neutral)
        if palette_key != self._palette_key:
            ramp = wheel_heat_colors(np.linspace(center - half_range, center + half_range, 256), center, half_range)
            self._texture = np.tile(np.rint(ramp * 255).astype(np.uint8)[None], (2, 1, 1))
            if neutral:
                self._texture[:] = 255
            self._palette_key = palette_key
        for slot, body in enumerate(self.bodies):
            wp.copy(self.transforms[slot], state.body_q, src_offset=body, count=1)
        is_mesh = getattr(spatial, "is_triangle_mesh", False)
        version = spatial.field_version if is_mesh else None
        uniform_key = None if uniform is None else tuple(np.asarray(uniform, dtype=float))
        color_key = (id(spatial), palette_key, uniform_key, version, spatial.ready, transient)
        # Legacy cylinder queries depend on the wheel's current rotation.
        # Actual-mesh temperatures are attached to material vertices and have
        # an explicit field version, so they need no re-upload between steps.
        legacy_dynamic = not is_mesh and uniform is None and (spatial.ready or transient)
        update_colors = color_key != self._color_key or legacy_dynamic
        if (
            update_colors
            and uniform is None
            and is_mesh
            and (self.mesh_field_owner is not spatial or self.mesh_field_version != version)
        ):
            self.mesh_values = spatial.evaluate_points(self.reference_points)
            self.mesh_field_version = version
            self.mesh_field_owner = spatial
        for part, (slot, name, local, points, indices, uv, normals) in enumerate(self.meshes):
            if update_colors:
                values = np.full(len(local), center)
                if uniform is not None:
                    values[:] = uniform[slot]
                elif is_mesh:
                    values = self.mesh_values[self.point_offsets[part] : self.point_offsets[part + 1]]
                elif spatial.ready or transient:
                    sample_points = local
                    if slot < 4:
                        relative = wp.quat_inverse(chassis_rotation) * wp.quat(*poses[self.bodies[slot], 3:])
                        rotation = np.asarray(wp.quat_to_matrix(relative)).reshape(3, 3)
                        sample_points = local @ rotation.T
                    else:
                        sample_points = local + np.array([0, 0, 0.75]) - spatial.centers[4]
                    values = spatial.evaluate(slot, sample_points, transient=transient)
                u = (np.clip((values - center) / half_range, -1, 1) + 1) / 2
                uv.assign(np.column_stack([(u * 255 + 0.5) / 256, np.full(len(u), 0.5)]).astype(np.float32))
                viewer.log_mesh(
                    name,
                    points,
                    indices,
                    normals=normals,
                    uvs=uv,
                    texture=self._texture,
                    hidden=True,
                    color=(1.0, 1.0, 1.0),
                    roughness=1.0,
                )
            viewer.log_instances(
                name + "/instance", name, self.transforms[slot], self.scales, self.colors, self.materials
            )
        self._color_key = color_key
        # A distant Sun is represented by parallel rays, not an inverse-square
        # lamp at this display marker. Fix its world position once, so neither
        # the marker nor the ray segments follow subsequent rover motion.
        if self.source_position is None:
            self.source_position = poses[0, :3].copy() + spatial.sun * 42.0
        marker = self.source_position
        source_key = (*marker, *spatial.sun, spatial.flux == 0)
        if source_key == self._source_key:
            return
        viewer.log_points(
            "/solar_source",
            wp.array([marker], dtype=wp.vec3, device=self.device),
            radii=wp.array([1.5], dtype=float, device=self.device),
            colors=wp.array([(1.0, 0.75, 0.12)], dtype=wp.vec3, device=self.device),
            hidden=spatial.flux == 0,
        )
        offsets = np.array([[0, -2.0, 0], [0, 0, 0], [0, 2.0, 0]])
        starts = marker + offsets
        ends = starts - spatial.sun * 6.0
        viewer.log_lines(
            "/solar_rays",
            wp.array(starts, dtype=wp.vec3, device=self.device),
            wp.array(ends, dtype=wp.vec3, device=self.device),
            colors=(1.0, 0.65, 0.1),
            hidden=spatial.flux == 0,
        )
        self._source_key = source_key
