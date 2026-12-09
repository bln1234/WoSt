# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Stage 1: Newton multi-body Lunar Rover scene with OpenUSD export and GPU mesh sync."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
import warp as wp

import newton
from .lunar_env import ThermalMaterial, classify_part_material


@wp.kernel
def transform_vertices_kernel(
    local_verts: wp.array(dtype=wp.vec3),
    vert_body_ids: wp.array(dtype=int),
    body_q: wp.array(dtype=wp.transform),
    world_verts: wp.array(dtype=wp.vec3),
):
    tid = wp.tid()
    if tid >= local_verts.shape[0]:
        return
    b_id = vert_body_ids[tid]
    world_verts[tid] = wp.transform_point(body_q[b_id], local_verts[tid])


@dataclass
class RoverPart:
    name: str
    body_id: int
    local_vertices: np.ndarray  # (V, 3) float32
    triangles: np.ndarray       # (F, 3) int32 (local vertex indices)
    vertex_offset: int
    face_offset: int
    material: ThermalMaterial
    is_wheel: bool = False
    is_antenna: bool = False
    is_cold_plate: bool = False
    has_internal_heat: bool = False


def _weld_and_orient_closed_mesh(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weld seam vertices within 1e-5 m and ensure outward-facing orientation."""
    verts = np.asarray(vertices, dtype=np.float32)
    tris = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    _, first, inv = np.unique(
        np.round(verts.astype(np.float64) / 1.0e-5).astype(np.int64),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    pts = verts[first]
    f_welded = inv[tris].astype(np.int32)
    # Remove degenerate triangles
    valid = (f_welded[:, 0] != f_welded[:, 1]) & (f_welded[:, 1] != f_welded[:, 2]) & (f_welded[:, 2] != f_welded[:, 0])
    f_welded = f_welded[valid]
    if len(f_welded) == 0:
        return pts, f_welded
    a = pts[f_welded[:, 0]].astype(np.float64)
    b = pts[f_welded[:, 1]].astype(np.float64)
    c = pts[f_welded[:, 2]].astype(np.float64)
    vol = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0
    if vol < 0.0:
        f_welded = f_welded[:, [0, 2, 1]].copy()
    return pts, f_welded


def _make_box_mesh(size: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    sx, sy, sz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    pts = np.array(
        [
            [-sx, -sy, -sz], [sx, -sy, -sz], [sx, sy, -sz], [-sx, sy, -sz],
            [-sx, -sy, sz],  [sx, -sy, sz],  [sx, sy, sz],  [-sx, sy, sz],
        ],
        dtype=np.float32,
    )
    tris = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.int32,
    )
    return pts, tris


class LunarRoverThermalScene:
    """Builds a new Newton multi-body Lunar Rover scene with GPU mesh sync & OpenUSD export."""

    def __init__(self, model_path: str | Path, device: str | wp.Device = "cuda:0"):
        self.model_path = Path(model_path)
        self.device = wp.get_device(device)
        self.parts: list[RoverPart] = []

        # Load GLB scene as individual meshes
        scene = trimesh.load(str(self.model_path), force="scene")
        # Convert GLB Y-up -> Newton Z-up: (x, y, z) -> (x, -z, y)
        rot_yup_to_zup = np.array(
            [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64
        )

        raw_parts: list[tuple[str, np.ndarray, np.ndarray]] = []
        for node_name in scene.graph.nodes_geometry:
            tf, geom_name = scene.graph[node_name]
            geom = scene.geometry[geom_name]
            if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
                continue
            v_hom = np.hstack([geom.vertices, np.ones((len(geom.vertices), 1))])
            v_world = (v_hom @ tf.T)[:, :3]
            v_zup = (v_world @ rot_yup_to_zup.T).astype(np.float32)
            pts, tris = _weld_and_orient_closed_mesh(v_zup, geom.faces)
            if len(tris) < 4:
                continue
            raw_parts.append((node_name, pts, tris))

        # Group into chassis body + 4 rotating wheel bodies + 1 articulating antenna body
        builder = newton.ModelBuilder()
        builder.add_ground_plane()

        all_pts = np.vstack([p[1] for p in raw_parts])
        rover_center = 0.5 * (all_pts.min(axis=0) + all_pts.max(axis=0))
        rover_center[2] = float(all_pts[:, 2].min())

        # Create primary chassis body
        chassis_body = builder.add_body(
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
            label="lunar_rover_chassis",
        )
        self.chassis_body = chassis_body
        self.wheel_bodies: list[tuple[int, np.ndarray]] = []
        self.antenna_body: tuple[int, np.ndarray] | None = None

        # Pre-scan wheel & antenna centers
        wheel_groups: dict[str, list[int]] = {}
        antenna_indices: list[int] = []
        for idx, (name, pts, _) in enumerate(raw_parts):
            lname = name.lower()
            if "wheel" in lname or "tire" in lname:
                # Group by quadrant (x>0/x<0, y>0/y<0)
                c = pts.mean(axis=0)
                key = f"wheel_{'R' if c[0] >= 0 else 'L'}_{'F' if c[1] >= 0 else 'B'}"
                wheel_groups.setdefault(key, []).append(idx)
            elif "antenna" in lname or "dish" in lname:
                antenna_indices.append(idx)

        part_body_map: dict[int, tuple[int, np.ndarray]] = {}
        for wkey, idxs in wheel_groups.items():
            wpts = np.vstack([raw_parts[i][1] for i in idxs])
            wcenter = 0.5 * (wpts.min(axis=0) + wpts.max(axis=0))
            b_id = builder.add_body(
                xform=wp.transform(wp.vec3(*wcenter.tolist()), wp.quat_identity()),
                label=wkey,
            )
            self.wheel_bodies.append((b_id, wcenter.astype(np.float32)))
            for i in idxs:
                part_body_map[i] = (b_id, wcenter.astype(np.float32))

        if antenna_indices:
            apts = np.vstack([raw_parts[i][1] for i in antenna_indices])
            acenter = 0.5 * (apts.min(axis=0) + apts.max(axis=0))
            b_ant = builder.add_body(
                xform=wp.transform(wp.vec3(*acenter.tolist()), wp.quat_identity()),
                label="lunar_rover_antenna",
            )
            self.antenna_body = (b_ant, acenter.astype(np.float32))
            for i in antenna_indices:
                part_body_map[i] = (b_ant, acenter.astype(np.float32))

        # Add a dedicated rear solar panel + active cold plate for demonstration
        max_z = float(all_pts[:, 2].max())
        min_y = float(all_pts[:, 1].min())
        sp_pts, sp_tris = _make_box_mesh((1.25, 0.72, 0.03))
        sp_center = np.array([0.0, min_y + 0.55, max_z - 0.35], dtype=np.float32)
        raw_parts.append(("solar_array_panel", sp_pts + sp_center, sp_tris))

        cp_pts, cp_tris = _make_box_mesh((0.36, 0.36, 0.06))
        cp_center = np.array([0.0, 0.0, float(all_pts[:, 2].min()) + 0.68], dtype=np.float32)
        raw_parts.append(("thermal_cold_plate", cp_pts + cp_center, cp_tris))

        # Assemble Newton shapes and merged GPU buffers
        local_verts_list: list[np.ndarray] = []
        vert_bodies_list: list[np.ndarray] = []
        global_tris_list: list[np.ndarray] = []
        tri_part_list: list[np.ndarray] = []
        tri_alpha_list: list[np.ndarray] = []
        tri_eps_list: list[np.ndarray] = []
        tri_k_list: list[np.ndarray] = []

        v_offset = 0
        f_offset = 0
        for idx, (name, pts, tris) in enumerate(raw_parts):
            b_id, origin = part_body_map.get(idx, (chassis_body, np.zeros(3, dtype=np.float32)))
            local_pts = (pts - origin).astype(np.float32)
            mat = classify_part_material(name)
            lname = name.lower()
            is_wheel = idx in part_body_map and any(b_id == wb[0] for wb in self.wheel_bodies)
            is_ant = self.antenna_body is not None and b_id == self.antenna_body[0]
            is_cold = "cold_plate" in lname
            has_heat = any(k in lname for k in ("controller", "box", "battery", "spindle", "motor"))

            mesh = newton.Mesh(local_pts, tris.reshape(-1))
            builder.add_shape_mesh(
                body=b_id,
                mesh=mesh,
                xform=wp.transform_identity(),
            )

            part = RoverPart(
                name=name,
                body_id=b_id,
                local_vertices=local_pts,
                triangles=tris,
                vertex_offset=v_offset,
                face_offset=f_offset,
                material=mat,
                is_wheel=is_wheel,
                is_antenna=is_ant,
                is_cold_plate=is_cold,
                has_internal_heat=has_heat,
            )
            self.parts.append(part)

            n_v = len(local_pts)
            n_f = len(tris)
            local_verts_list.append(local_pts)
            vert_bodies_list.append(np.full(n_v, b_id, dtype=np.int32))
            global_tris_list.append(tris + v_offset)
            tri_part_list.append(np.full(n_f, len(self.parts) - 1, dtype=np.int32))
            tri_alpha_list.append(np.full(n_f, mat.alpha_solar, dtype=np.float32))
            tri_eps_list.append(np.full(n_f, mat.epsilon_ir, dtype=np.float32))
            tri_k_list.append(np.full(n_f, mat.conductivity, dtype=np.float32))

            v_offset += n_v
            f_offset += n_f

        self.model = builder.finalize(device=self.device)
        self.state = self.model.state()
        self.base_body_q = self.state.body_q.numpy().copy()

        self.local_vertices_np = np.vstack(local_verts_list).astype(np.float32)
        self.vert_body_ids_np = np.concatenate(vert_bodies_list).astype(np.int32)
        self.triangles_np = np.vstack(global_tris_list).astype(np.int32)
        self.face_part_id = np.concatenate(tri_part_list).astype(np.int32)
        self.tri_alpha_np = np.concatenate(tri_alpha_list).astype(np.float32)
        self.tri_eps_np = np.concatenate(tri_eps_list).astype(np.float32)
        self.tri_k_np = np.concatenate(tri_k_list).astype(np.float32)

        # GPU arrays for fast sync & shadow raytracing
        self.local_vertices = wp.array(self.local_vertices_np, dtype=wp.vec3, device=self.device)
        self.vert_body_ids = wp.array(self.vert_body_ids_np, dtype=int, device=self.device)
        self.world_vertices = wp.zeros(len(self.local_vertices_np), dtype=wp.vec3, device=self.device)
        self.gpu_indices = wp.array(self.triangles_np.reshape(-1), dtype=int, device=self.device)
        self.gpu_tris = wp.array(self.triangles_np, dtype=wp.vec3i, device=self.device)
        self.tri_alpha = wp.array(self.tri_alpha_np, dtype=float, device=self.device)
        self.tri_eps = wp.array(self.tri_eps_np, dtype=float, device=self.device)
        self.tri_k = wp.array(self.tri_k_np, dtype=float, device=self.device)

        self.sync_world_mesh()
        self.shadow_mesh = wp.Mesh(points=self.world_vertices, indices=self.gpu_indices)

    def sync_world_mesh(self) -> None:
        wp.launch(
            transform_vertices_kernel,
            dim=len(self.local_vertices_np),
            inputs=[self.local_vertices, self.vert_body_ids, self.state.body_q],
            outputs=[self.world_vertices],
            device=self.device,
        )
        wp.synchronize_device(self.device)
        if hasattr(self, "shadow_mesh"):
            self.shadow_mesh.refit()

    def update_kinematics(self, sim_time: float, wheel_rpm: float = 10.0, antenna_osc_rad: float = 0.25) -> None:
        """Animate rover motion, wheel rotation, and antenna sweep in Newton state + refit GPU mesh."""
        q_np = self.base_body_q.copy()
        # Spin wheels around X-axis
        omega = wheel_rpm * 2.0 * np.pi / 60.0
        half_ang = 0.5 * omega * sim_time
        q_wheel = np.array([np.sin(half_ang), 0.0, 0.0, np.cos(half_ang)], dtype=np.float32)
        for b_id, _ in self.wheel_bodies:
            q_np[b_id, 3:7] = q_wheel

        # Gently sweep antenna around Z-axis
        if self.antenna_body is not None:
            b_ant, _ = self.antenna_body
            ha = 0.5 * antenna_osc_rad * np.sin(0.8 * sim_time)
            q_np[b_ant, 3:7] = np.array([0.0, 0.0, np.sin(ha), np.cos(ha)], dtype=np.float32)

        self.state.body_q.assign(q_np)
        self.sync_world_mesh()

    def compute_world_normals(self) -> wp.array:
        pts = self.world_vertices.numpy()
        v0 = pts[self.triangles_np[:, 0]]
        v1 = pts[self.triangles_np[:, 1]]
        v2 = pts[self.triangles_np[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        n = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1.0e-12)
        return wp.array(n.astype(np.float32), dtype=wp.vec3, device=self.device)

    def get_camera_presets(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        pts = self.world_vertices.numpy()
        low, high = pts.min(axis=0), pts.max(axis=0)
        center = 0.5 * (low + high)
        diag = float(np.linalg.norm(high - low))

        presets: dict[str, tuple[np.ndarray, np.ndarray]] = {
            "panorama": (center + np.array([0.85, -1.05, 0.55]) * diag, center),
        }

        for key, keywords, offset in (
            ("wheel", ("wheel", "tire"), np.array([1.1, -1.2, 0.45])),
            ("antenna", ("antenna", "dish"), np.array([0.9, -1.0, 0.6])),
            ("panel", ("solar", "controller", "box"), np.array([0.8, -1.1, 0.9])),
        ):
            matched = [p for p in self.parts if any(k in p.name.lower() for k in keywords)]
            if matched:
                p0 = matched[0]
                local = pts[p0.vertex_offset : p0.vertex_offset + len(p0.local_vertices)]
                t = 0.5 * (local.min(axis=0) + local.max(axis=0))
                ext = max(float(np.linalg.norm(local.max(axis=0) - local.min(axis=0))), 0.45)
                presets[key] = (t + offset * ext, t)
            else:
                presets[key] = presets["panorama"]
        return presets

    def export_usd(self, usd_path: str | Path) -> Path:
        """Export the lunar rover assembly as a clean ASCII OpenUSD (.usda) file."""
        usd_path = Path(usd_path)
        usd_path.parent.mkdir(parents=True, exist_ok=True)
        pts = self.world_vertices.numpy()
        tris = self.triangles_np

        lines = [
            "#usda 1.0",
            "(",
            '    defaultPrim = "LunarRover"',
            '    upAxis = "Z"',
            "    metersPerUnit = 1.0",
            ")",
            "",
            'def Xform "LunarRover" {',
            '    def Mesh "SurfaceMesh" {',
            f"        int[] faceVertexCounts = [{', '.join(['3'] * len(tris))}]",
            f"        int[] faceVertexIndices = [{', '.join(map(str, tris.reshape(-1).tolist()))}]",
            "        point3f[] points = ["
            + ", ".join(f"({p[0]:.5f}, {p[1]:.5f}, {p[2]:.5f})" for p in pts)
            + "]",
            "    }",
            "}",
        ]
        usd_path.write_text("\n".join(lines), encoding="utf-8")
        return usd_path
