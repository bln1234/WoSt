# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Scene 2: High-Voltage Tip Discharge — Lightning Rod Electrostatics via GPU Walk-on-Spheres.

Uses Exterior Laplace Walk-on-Spheres (WoS) directly on a 3D Franklin lightning rod
triangle mesh (base pedestal, ceramic insulator skirts, tapered copper mast, sharp needle
tip, and 4 angled corona collector prongs) under a charged thundercloud.

Features:
- Genuine mesh-free GPU WoS solving Delta phi = 0 and E = -grad(phi) around sharp tips
- High-contrast vertical slice plane showing |E| field concentration + equipotential contours
- 3D electric field lines converging sharply onto the rod tip
- Real-time Dielectric Breakdown (Lichtenberg) corona & branching plasma arcs guided by WoS E-field
- Interactive Cloud Voltage, Slice offset, and Corona Discharge controls (>30 FPS)

Run:
    python -m newton.examples wost_lightning_rod
"""

from __future__ import annotations

import math
import time

import numpy as np
import warp as wp
from PIL import Image

import newton
import newton.examples
from newton.examples.wost.wost_core import (
    colormap_electric,
    colormap_plasma,
    compute_vertex_normals,
    configure_dark_studio,
    wos_exterior_potential_and_field_kernel,
)


def _build_lathe_mesh(profile_rz: list[tuple[float, float]], sectors: int = 36) -> tuple[np.ndarray, np.ndarray]:
    """Revolve a 2D (r, z) profile around the Z-axis into a closed triangle mesh."""
    verts = []
    rings = len(profile_rz)
    for r, z in profile_rz:
        for s in range(sectors):
            ang = 2.0 * math.pi * s / sectors
            verts.append([r * math.cos(ang), r * math.sin(ang), z])
    verts_np = np.asarray(verts, dtype=np.float32)

    tris = []
    for i in range(rings - 1):
        for s in range(sectors):
            sn = (s + 1) % sectors
            a = i * sectors + s
            b = i * sectors + sn
            c = (i + 1) * sectors + s
            d = (i + 1) * sectors + sn
            tris.append([a, b, d])
            tris.append([a, d, c])
    return verts_np, np.asarray(tris, dtype=np.int32)


def _build_prong(base_z: float, angle: float, length: float = 0.42, tilt: float = 0.58) -> tuple[np.ndarray, np.ndarray]:
    """Build one angled conical corona collector prong."""
    profile = [(0.024, 0.0), (0.018, length * 0.45), (0.008, length * 0.85), (0.001, length)]
    v, t = _build_lathe_mesh(profile, sectors=16)
    # Tilt away from Z-axis along X, then rotate by azimuth angle
    ct, st = math.cos(tilt), math.sin(tilt)
    x1 = v[:, 0] * ct + v[:, 2] * st
    y1 = v[:, 1]
    z1 = -v[:, 0] * st + v[:, 2] * ct
    ca, sa = math.cos(angle), math.sin(angle)
    xr = x1 * ca - y1 * sa
    yr = x1 * sa + y1 * ca
    vr = np.stack([xr, yr, z1 + base_z], axis=1).astype(np.float32)
    return vr, t


def build_lightning_rod_geometry() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a detailed Franklin lightning rod + insulator + rooftop base mesh."""
    # Main tapered mast + ceramic insulator sheds + sharp needle tip at z = 2.45 m
    mast_profile = [
        (0.45, 0.00),
        (0.45, 0.14),
        (0.28, 0.16),
        (0.22, 0.28),
        # Insulator shed 1
        (0.32, 0.34),
        (0.32, 0.38),
        (0.16, 0.43),
        # Insulator shed 2
        (0.30, 0.50),
        (0.30, 0.54),
        (0.15, 0.59),
        # Insulator shed 3
        (0.28, 0.66),
        (0.28, 0.70),
        (0.12, 0.76),
        # Metallic collar & tapered copper rod
        (0.085, 0.82),
        (0.060, 1.35),
        (0.042, 1.80),
        # Collector ring bulb
        (0.075, 1.88),
        (0.075, 1.94),
        (0.036, 2.02),
        # Razor-sharp Franklin tip
        (0.018, 2.28),
        (0.005, 2.42),
        (0.0008, 2.48),
    ]
    v_mast, t_mast = _build_lathe_mesh(mast_profile, sectors=36)

    parts_v = [v_mast]
    parts_t = [t_mast]
    offset = len(v_mast)
    for k in range(4):
        vp, tp = _build_prong(base_z=1.91, angle=k * math.pi * 0.5 + math.pi * 0.25)
        parts_v.append(vp)
        parts_t.append(tp + offset)
        offset += len(vp)

    verts = np.vstack(parts_v).astype(np.float32)
    tris = np.vstack(parts_t).astype(np.int32)
    normals = compute_vertex_normals(verts, tris)
    tip_pos = np.array([0.0, 0.0, 2.48], dtype=np.float32)
    return verts, tris, normals, tip_pos


@wp.kernel
def wos_lightning_field_kernel(
    query_points: wp.array[wp.vec3],
    rod_mesh: wp.uint64,
    cloud_z: float,
    cloud_voltage: float,
    ground_z: float,
    rod_voltage: float,
    eps: float,
    n_walks: int,
    max_steps: int,
    seed: int,
    out_potential: wp.array[float],
    out_efield: wp.array[wp.vec3],
):
    """Exterior Laplace Walk-on-Spheres between grounded lightning rod (z=0..2.48) and cloud (z=cloud_z)."""
    tid = wp.tid()
    if tid >= query_points.shape[0]:
        return

    x0 = query_points[tid]
    rng = wp.rand_init(seed, tid)

    d_ground0 = wp.max(x0[2] - ground_z, 0.0)
    d_cloud0 = wp.max(cloud_z - x0[2], 0.0)
    q0 = wp.mesh_query_point_no_sign(rod_mesh, x0, 12.0)
    d_rod0 = 12.0
    if q0.result:
        cp0 = wp.mesh_eval_position(rod_mesh, q0.face, q0.u, q0.v)
        d_rod0 = wp.length(cp0 - x0)

    if d_rod0 < eps or d_ground0 < eps:
        out_potential[tid] = rod_voltage
        out_efield[tid] = wp.vec3(0.0, 0.0, 0.0)
        return
    if d_cloud0 < eps:
        out_potential[tid] = cloud_voltage
        out_efield[tid] = wp.vec3(0.0, 0.0, 0.0)
        return

    R0 = wp.min(d_rod0, wp.min(d_ground0, d_cloud0))
    phi_sum = float(0.0)
    grad_sum = wp.vec3(0.0, 0.0, 0.0)

    for _w in range(n_walks):
        # Sample unit direction
        u1 = wp.randf(rng)
        u2 = wp.randf(rng)
        z = 1.0 - 2.0 * u1
        rr = wp.sqrt(wp.max(0.0, 1.0 - z * z))
        ang = 6.28318530718 * u2
        d0 = wp.vec3(rr * wp.cos(ang), rr * wp.sin(ang), z)

        for sgn_i in range(2):
            dir0 = d0 if sgn_i == 0 else -d0
            x = x0 + R0 * dir0
            val = float(0.0)
            for _s in range(max_steps):
                dg = x[2] - ground_z
                if dg < eps:
                    val = rod_voltage
                    break
                dc = cloud_z - x[2]
                if dc < eps:
                    val = cloud_voltage
                    break
                if wp.length(wp.vec2(x[0], x[1])) > 10.0:
                    # Far-field uniform atmospheric gradient between ground and cloud
                    t_far = wp.clamp((x[2] - ground_z) / wp.max(cloud_z - ground_z, 1.0e-4), 0.0, 1.0)
                    val = rod_voltage + t_far * (cloud_voltage - rod_voltage)
                    break

                qm = wp.mesh_query_point_no_sign(rod_mesh, x, 12.0)
                dm = 12.0
                if qm.result:
                    cp = wp.mesh_eval_position(rod_mesh, qm.face, qm.u, qm.v)
                    dm = wp.length(cp - x)
                if dm < eps:
                    val = rod_voltage
                    break

                R = wp.min(dm, wp.min(dg, dc))
                u1s = wp.randf(rng)
                u2s = wp.randf(rng)
                zs = 1.0 - 2.0 * u1s
                rrs = wp.sqrt(wp.max(0.0, 1.0 - zs * zs))
                angs = 6.28318530718 * u2s
                x = x + R * wp.vec3(rrs * wp.cos(angs), rrs * wp.sin(angs), zs)

            phi_sum = phi_sum + val
            grad_sum = grad_sum + (3.0 / wp.max(R0, eps)) * val * dir0

    inv_n = 1.0 / float(2 * n_walks)
    out_potential[tid] = phi_sum * inv_n
    out_efield[tid] = -(grad_sum * inv_n)


def create_parser():
    parser = newton.examples.create_parser()
    parser.set_defaults(num_frames=0, device="cuda:0")
    parser.add_argument("--cloud-kv", type=float, default=120.0, help="Thundercloud potential magnitude [kV]")
    parser.add_argument("--wos-walks", type=int, default=32, help="Antithetic WoS walk pairs per slice/grid query")
    return parser


class Example:
    """High-voltage lightning rod tip discharge simulation via GPU Walk-on-Spheres."""

    def __init__(self, viewer, args=None):
        self.args = args or newton.examples.default_args(create_parser())
        self.viewer = viewer
        self.device = wp.get_device(self.args.device)

        self.cloud_kv = float(self.args.cloud_kv)
        self.cloud_z = 4.2
        self.ground_z = 0.0
        self.slice_y = 0.0
        self.show_slice = True
        self.show_field_lines = True
        self.show_corona = True
        self.slice_mode = 0  # 0 = |E| Field Intensity + Contours, 1 = Potential phi
        self.frame = 0
        self.last_fps = 60.0
        self.last_wos_ms = 0.0
        self.tip_efield_peak = 0.0
        self.static_logged = False

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        self.model = builder.finalize(device=self.device)
        self.viewer.set_model(self.model)

        configure_dark_studio(
            self.viewer,
            sky_rgb=(0.012, 0.015, 0.032),
            ambient_sky=(0.04, 0.05, 0.09),
            ambient_ground=(0.015, 0.015, 0.025),
            diffuse_scale=1.6,
            specular_scale=0.85,
            exposure=1.3,
            sun_direction=(0.4, -0.6, 0.7),
            show_shadows=False,
        )

        # 1. Lightning rod geometry
        rod_v, rod_t, rod_n, self.tip_pos = build_lightning_rod_geometry()
        self.rod_points = wp.array(rod_v, dtype=wp.vec3, device=self.device)
        self.rod_indices = wp.array(rod_t.reshape(-1), dtype=wp.int32, device=self.device)
        self.rod_normals = wp.array(rod_n, dtype=wp.vec3, device=self.device)
        self.rod_mesh = wp.Mesh(points=self.rod_points, indices=self.rod_indices)

        # Ground rooftop slab & overhead dark thundercloud disk
        self._build_environment_meshes()

        # 2. High-res 2D vertical slice queried directly by GPU WoS!
        self.slice_w = 112
        self.slice_h = 96
        self._build_slice_mesh()

        # 3. 3D field grid for 3D streamlines + Lichtenberg breakdown arcs
        self.grid_res = (26, 26, 30)
        self.grid_min = np.array([-2.2, -2.2, 0.05], dtype=np.float32)
        self.grid_max = np.array([2.2, 2.2, self.cloud_z - 0.05], dtype=np.float32)
        xs = np.linspace(self.grid_min[0], self.grid_max[0], self.grid_res[0], dtype=np.float32)
        ys = np.linspace(self.grid_min[1], self.grid_max[1], self.grid_res[1], dtype=np.float32)
        zs = np.linspace(self.grid_min[2], self.grid_max[2], self.grid_res[2], dtype=np.float32)
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        self.grid_pts_gpu = wp.array(np.stack([gx, gy, gz], axis=-1).reshape(-1, 3), dtype=wp.vec3, device=self.device)
        self.grid_phi_gpu = wp.empty(len(self.grid_pts_gpu), dtype=float, device=self.device)
        self.grid_ef_gpu = wp.empty(len(self.grid_pts_gpu), dtype=wp.vec3, device=self.device)

        # Initial GPU WoS solve
        self.solve_wos_field()
        self._build_corona_sparks_and_arcs()

        if hasattr(self.viewer, "set_camera"):
            self.viewer.set_camera(wp.vec3(0.0, -5.2, 2.25), -5.0, 90.0)

    def _build_environment_meshes(self):
        # Dark slate rooftop base
        bv = np.array(
            [[-4.5, -4.5, 0.0], [4.5, -4.5, 0.0], [4.5, 4.5, 0.0], [-4.5, 4.5, 0.0]],
            dtype=np.float32,
        )
        bt = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        bn = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (4, 1))
        self.ground_points = wp.array(bv, dtype=wp.vec3, device=self.device)
        self.ground_indices = wp.array(bt.reshape(-1), dtype=wp.int32, device=self.device)
        self.ground_normals = wp.array(bn, dtype=wp.vec3, device=self.device)

        # Overhead thundercloud electrode canopy at z = cloud_z
        cv, ct = _build_lathe_mesh([(0.01, self.cloud_z + 0.35), (2.2, self.cloud_z + 0.15), (3.0, self.cloud_z), (0.01, self.cloud_z)], sectors=32)
        cn = compute_vertex_normals(cv, ct)
        self.cloud_points = wp.array(cv, dtype=wp.vec3, device=self.device)
        self.cloud_indices = wp.array(ct.reshape(-1), dtype=wp.int32, device=self.device)
        self.cloud_normals = wp.array(cn, dtype=wp.vec3, device=self.device)

    def _build_slice_mesh(self):
        xs = np.linspace(-2.4, 2.4, self.slice_w, dtype=np.float32)
        zs = np.linspace(0.03, self.cloud_z - 0.03, self.slice_h, dtype=np.float32)
        xx, zz = np.meshgrid(xs, zs, indexing="xy")
        yy = np.full_like(xx, self.slice_y)
        self.slice_verts_np = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3).astype(np.float32)
        u = np.linspace(0.0, 1.0, self.slice_w, dtype=np.float32)
        v = np.linspace(0.0, 1.0, self.slice_h, dtype=np.float32)
        uu, vv = np.meshgrid(u, v, indexing="xy")
        uvs = np.stack([uu, 1.0 - vv], axis=-1).reshape(-1, 2).astype(np.float32)

        tris = []
        for j in range(self.slice_h - 1):
            for i in range(self.slice_w - 1):
                a = j * self.slice_w + i
                b = a + 1
                c = a + self.slice_w
                d = c + 1
                tris.append([a, b, d])
                tris.append([a, d, c])
        tris_np = np.asarray(tris, dtype=np.int32)
        norms = np.tile(np.array([[0.0, -1.0, 0.0]], dtype=np.float32), (len(self.slice_verts_np), 1))

        self.slice_points_gpu = wp.array(self.slice_verts_np, dtype=wp.vec3, device=self.device)
        self.slice_indices_gpu = wp.array(tris_np.reshape(-1), dtype=wp.int32, device=self.device)
        self.slice_normals_gpu = wp.array(norms, dtype=wp.vec3, device=self.device)
        self.slice_uvs_gpu = wp.array(uvs, dtype=wp.vec2, device=self.device)
        self.slice_phi_gpu = wp.empty(len(self.slice_verts_np), dtype=float, device=self.device)
        self.slice_ef_gpu = wp.empty(len(self.slice_verts_np), dtype=wp.vec3, device=self.device)
        self.slice_tex = np.zeros((self.slice_h, self.slice_w, 3), dtype=np.uint8)

    def solve_wos_field(self):
        """Solve Laplace equation directly on both the high-res 2D slice and 3D grid via GPU WoS."""
        t0 = time.perf_counter()
        self.slice_verts_np[:, 1] = self.slice_y
        self.slice_points_gpu = wp.array(self.slice_verts_np, dtype=wp.vec3, device=self.device)

        # Direct high-res WoS on the 2D slice plane (112x96 = 10,752 points!)
        wp.launch(
            wos_lightning_field_kernel,
            dim=len(self.slice_verts_np),
            inputs=[
                self.slice_points_gpu,
                self.rod_mesh.id,
                self.cloud_z,
                self.cloud_kv,
                self.ground_z,
                0.0,
                0.012,
                int(self.args.wos_walks),
                28,
                503 + self.frame,
                self.slice_phi_gpu,
                self.slice_ef_gpu,
            ],
            device=self.device,
        )

        # 3D WoS grid for 3D field lines & streamer guidance
        wp.launch(
            wos_lightning_field_kernel,
            dim=len(self.grid_pts_gpu),
            inputs=[
                self.grid_pts_gpu,
                self.rod_mesh.id,
                self.cloud_z,
                self.cloud_kv,
                self.ground_z,
                0.0,
                0.018,
                max(int(self.args.wos_walks) // 2, 12),
                24,
                907 + self.frame,
                self.grid_phi_gpu,
                self.grid_ef_gpu,
            ],
            device=self.device,
        )

        self.slice_phi_2d = self.slice_phi_gpu.numpy().reshape(self.slice_h, self.slice_w)
        ef_2d = self.slice_ef_gpu.numpy().reshape(self.slice_h, self.slice_w, 3)
        self.slice_emag_2d = np.linalg.norm(ef_2d, axis=-1)
        self.tip_efield_peak = float(np.percentile(self.slice_emag_2d, 99.6))

        self.ef_grid_np = self.grid_ef_gpu.numpy().reshape((*self.grid_res, 3))
        self._render_slice_texture()
        self._trace_3d_field_lines()
        self.last_wos_ms = (time.perf_counter() - t0) * 1000.0

    def _render_slice_texture(self):
        """Render glowing |E| tip concentration + crisp equipotential contour lines."""
        phi_norm = np.clip(self.slice_phi_2d / max(self.cloud_kv, 1.0), 0.0, 1.0)
        # Compress dynamic range with log1p so the sharp tip singularity shines vividly!
        scale = max(self.cloud_kv / self.cloud_z, 1.0)
        emag_norm = np.clip(np.log1p(self.slice_emag_2d / (0.65 * scale)) / 2.6, 0.0, 1.0)

        if self.slice_mode == 0:
            rgb = colormap_electric(emag_norm)
        else:
            rgb = colormap_plasma(phi_norm)

        # Crisp equipotential contour lines bending sharply over the needle tip
        contours = np.abs(np.sin(phi_norm * math.pi * 14.0))
        mask = np.clip((0.065 - contours) / 0.065, 0.0, 1.0)
        rgb = np.clip(rgb + mask[..., None] * np.array([0.45, 0.65, 0.85], dtype=np.float32), 0.0, 1.0)
        self.slice_tex = (rgb * 255.0).astype(np.uint8)

    def _sample_grid_e(self, pt: np.ndarray) -> np.ndarray:
        rel = (pt - self.grid_min) / np.maximum(self.grid_max - self.grid_min, 1e-5)
        if np.any(rel < 0.0) or np.any(rel >= 0.999):
            return np.array([0.0, 0.0, -self.cloud_kv / self.cloud_z], dtype=np.float32)
        ix = int(rel[0] * (self.grid_res[0] - 1))
        iy = int(rel[1] * (self.grid_res[1] - 1))
        iz = int(rel[2] * (self.grid_res[2] - 1))
        return self.ef_grid_np[ix, iy, iz]

    def _trace_3d_field_lines(self):
        """Trace 3D electric field lines from the thundercloud converging onto the rod tip & prongs."""
        starts = []
        ends = []
        cols = []
        # 24 field lines seeded in two rings near the cloud & mid-gap
        seeds = []
        for r in (0.18, 0.55, 1.15):
            count = 8 if r < 0.3 else 12
            for k in range(count):
                ang = 2.0 * math.pi * k / count + (0.2 if r > 0.4 else 0.0)
                seeds.append(np.array([r * math.cos(ang), r * math.sin(ang), self.cloud_z - 0.12], dtype=np.float32))

        for p0 in seeds:
            p = p0.copy()
            for _ in range(38):
                e = self._sample_grid_e(p)
                emag = float(np.linalg.norm(e))
                if emag < 1.0e-3:
                    break
                p_next = p + (e / emag) * 0.105
                if p_next[2] < 0.04:
                    break
                starts.append(p.copy())
                ends.append(p_next.copy())
                c_t = min(emag / max(self.tip_efield_peak * 0.75, 1.0), 1.0)
                cols.append(colormap_electric(np.array([0.25 + 0.75 * c_t], dtype=np.float32))[0])
                # Stop if reached near tip/mast
                if p_next[2] < 2.50 and math.hypot(p_next[0], p_next[1]) < 0.06:
                    break
                p = p_next

        self.fl_starts = wp.array(np.asarray(starts, dtype=np.float32), dtype=wp.vec3, device=self.device)
        self.fl_ends = wp.array(np.asarray(ends, dtype=np.float32), dtype=wp.vec3, device=self.device)
        self.fl_colors = wp.array(np.asarray(cols, dtype=np.float32), dtype=wp.vec3, device=self.device)

    def _build_corona_sparks_and_arcs(self):
        """Generate animated dielectric-breakdown lightning streamers & ionized corona plasma at the tip."""
        rng = np.random.default_rng(1000 + (self.frame // 2) * 37)
        # Breakdown intensity scales with cloud voltage above 55 kV threshold
        intensity = np.clip((self.cloud_kv - 45.0) / 95.0, 0.0, 1.0)

        arc_starts = []
        arc_ends = []
        arc_cols = []

        if intensity > 0.05:
            # Main upward leader from sharp Franklin tip guided along -E toward the thundercloud!
            num_leaders = 1 + int(intensity * 3)
            for lid in range(num_leaders):
                p = self.tip_pos + np.array([0.0, 0.0, 0.015], dtype=np.float32)
                steps = 12 + int(intensity * 18)
                for s in range(steps):
                    e = self._sample_grid_e(p)
                    emag = max(float(np.linalg.norm(e)), 1e-3)
                    # Leader propagates against E (toward high-V cloud) with stochastic dielectric jitter
                    up_dir = -e / emag
                    jitter = rng.normal(0.0, 0.32, 3).astype(np.float32)
                    step_dir = up_dir + jitter
                    step_dir /= max(float(np.linalg.norm(step_dir)), 1e-5)
                    p_next = p + step_dir * 0.095
                    if p_next[2] >= self.cloud_z - 0.02:
                        p_next[2] = self.cloud_z - 0.02
                        arc_starts.append(p.copy())
                        arc_ends.append(p_next.copy())
                        arc_cols.append([1.0, 0.96, 1.0])
                        break

                    arc_starts.append(p.copy())
                    arc_ends.append(p_next.copy())
                    if lid == 0:
                        arc_cols.append([0.92, 0.97, 1.0])
                    else:
                        arc_cols.append([0.55, 0.72, 1.0])

                    # Forked side branches!
                    if rng.random() < 0.28 * intensity:
                        bp = p_next.copy()
                        bdir = step_dir + rng.normal(0.0, 0.65, 3).astype(np.float32)
                        bdir[2] = abs(bdir[2]) * 0.7 + 0.2
                        bdir /= max(float(np.linalg.norm(bdir)), 1e-5)
                        for _b in range(rng.integers(3, 7)):
                            bp2 = bp + (bdir + rng.normal(0.0, 0.35, 3).astype(np.float32)) * 0.075
                            arc_starts.append(bp.copy())
                            arc_ends.append(bp2.copy())
                            arc_cols.append([0.48, 0.68, 1.0])
                            bp = bp2
                    p = p_next

            # Short corona brush discharges on the 4 angled collector prongs
            for k in range(4):
                ang = k * math.pi * 0.5 + math.pi * 0.25
                prong_tip = np.array(
                    [0.42 * math.sin(0.58) * math.cos(ang), 0.42 * math.sin(0.58) * math.sin(ang), 1.91 + 0.42 * math.cos(0.58)],
                    dtype=np.float32,
                )
                for _c in range(3):
                    p = prong_tip.copy()
                    for _s in range(4):
                        d = rng.normal(0.0, 1.0, 3).astype(np.float32)
                        d[2] = abs(d[2]) + 0.5
                        d /= max(float(np.linalg.norm(d)), 1e-5)
                        p2 = p + d * (0.045 * intensity)
                        arc_starts.append(p.copy())
                        arc_ends.append(p2.copy())
                        arc_cols.append([0.65, 0.85, 1.0])
                        p = p2

        if arc_starts:
            self.arc_starts = wp.array(np.asarray(arc_starts, dtype=np.float32), dtype=wp.vec3, device=self.device)
            self.arc_ends = wp.array(np.asarray(arc_ends, dtype=np.float32), dtype=wp.vec3, device=self.device)
            self.arc_colors = wp.array(np.asarray(arc_cols, dtype=np.float32), dtype=wp.vec3, device=self.device)
        else:
            self.arc_starts = None

        # Glowing ionized corona halo particles around the tip
        n_sparks = 160
        spark_r = rng.exponential(0.09 * (0.4 + intensity), n_sparks)
        theta = rng.uniform(0.0, math.pi, n_sparks)
        phi = rng.uniform(0.0, 2.0 * math.pi, n_sparks)
        sp = np.stack(
            [
                spark_r * np.sin(theta) * np.cos(phi),
                spark_r * np.sin(theta) * np.sin(phi),
                self.tip_pos[2] + spark_r * np.cos(theta) + 0.03,
            ],
            axis=1,
        ).astype(np.float32)
        sc = np.tile(np.array([[0.70, 0.90, 1.0]], dtype=np.float32), (n_sparks, 1))
        sc[spark_r < 0.05] = np.array([1.0, 0.95, 1.0], dtype=np.float32)
        self.spark_pos = wp.array(sp, dtype=wp.vec3, device=self.device)
        self.spark_colors = wp.array(sc, dtype=wp.vec3, device=self.device)
        self.spark_radii = wp.full(n_sparks, 0.011, dtype=float, device=self.device)

    def step(self):
        self.frame += 1
        if self.show_corona and (self.frame % 2 == 0):
            self._build_corona_sparks_and_arcs()

    def render(self):
        t0 = time.perf_counter()
        self.viewer.begin_frame(self.frame / 60.0)

        if not self.static_logged:
            self.viewer.log_mesh(
                "/lightning/ground",
                self.ground_points,
                self.ground_indices,
                normals=self.ground_normals,
                color=(0.10, 0.11, 0.14),
                roughness=0.85,
                metallic=0.1,
            )
            self.viewer.log_mesh(
                "/lightning/rod",
                self.rod_points,
                self.rod_indices,
                normals=self.rod_normals,
                color=(0.82, 0.56, 0.34),  # Polished copper lightning rod
                roughness=0.22,
                metallic=0.88,
            )
            self.viewer.log_mesh(
                "/lightning/cloud",
                self.cloud_points,
                self.cloud_indices,
                normals=self.cloud_normals,
                color=(0.14, 0.16, 0.24),
                roughness=0.95,
                metallic=0.0,
            )
            self.static_logged = True

        self.viewer.log_mesh(
            "/lightning/efield_slice",
            self.slice_points_gpu,
            self.slice_indices_gpu,
            normals=self.slice_normals_gpu,
            uvs=self.slice_uvs_gpu,
            texture=self.slice_tex,
            hidden=not self.show_slice,
            backface_culling=False,
            roughness=1.0,
            metallic=0.0,
        )

        self.viewer.log_lines(
            "/lightning/field_lines",
            self.fl_starts,
            self.fl_ends,
            self.fl_colors,
            hidden=not self.show_field_lines,
        )

        if self.arc_starts is not None:
            self.viewer.log_lines(
                "/lightning/plasma_arcs",
                self.arc_starts,
                self.arc_ends,
                self.arc_colors,
                hidden=not self.show_corona,
            )

        self.viewer.log_points(
            "/lightning/corona_halo",
            self.spark_pos,
            self.spark_radii,
            self.spark_colors,
            hidden=not self.show_corona,
        )

        self.viewer.end_frame()
        dt = time.perf_counter() - t0
        self.last_fps = 0.85 * self.last_fps + 0.15 * (1.0 / max(dt, 1e-6))

    def show_panel(self, ui):
        if ui.collapsing_header("High-Voltage Tip Discharge (GPU WoS)", ui.TreeNodeFlags_.default_open.value):
            ui.text(f"Live FPS: {self.last_fps:.1f} | WoS Solve: {self.last_wos_ms:.1f} ms")
            ui.text(f"Peak Tip |E|: {self.tip_efield_peak:.1f} kV/m (Breakdown ~30 kV/m)")

            changed_v, new_kv = ui.slider_float("Cloud Voltage [kV]", self.cloud_kv, 20.0, 220.0)
            changed_y, new_sy = ui.slider_float("Slice Plane Y [m]", self.slice_y, -1.2, 1.2)
            if changed_v or changed_y:
                self.cloud_kv = new_kv
                self.slice_y = new_sy
                self.solve_wos_field()

            changed_m, new_m = ui.checkbox("Show Potential (instead of |E|)", self.slice_mode == 1)
            if changed_m:
                self.slice_mode = 1 if new_m else 0
                self._render_slice_texture()

            _, self.show_slice = ui.checkbox("Show WoS Field Slice", self.show_slice)
            _, self.show_field_lines = ui.checkbox("Show 3D E-Field Lines", self.show_field_lines)
            _, self.show_corona = ui.checkbox("Show Tip Corona & Lightning Arcs", self.show_corona)

    def test_final(self):
        assert np.isfinite(self.slice_phi_2d).all(), "Non-finite potential on slice"
        assert self.tip_efield_peak > 0.0, "Zero tip electric field"


def main():
    parser = create_parser()
    viewer, args = newton.examples.init(parser)
    example = Example(viewer, args)
    interactive = args.viewer == "gl" and not args.headless and not args.test
    if hasattr(viewer, "hide_loading_splash"):
        viewer.hide_loading_splash()
    if interactive and hasattr(viewer, "register_ui_callback"):
        viewer._paused = False
        viewer.show_ui = True
        viewer.register_ui_callback(example.show_panel, position="panel")
    newton.examples.run(example, args)


if __name__ == "__main__":
    main()
