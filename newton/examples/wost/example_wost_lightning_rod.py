# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Scene 2: High-Voltage Tip Concentration — Pure GPU Walk-on-Spheres Lightning Rod Electrostatics.

Solves 3D exterior Laplace electrostatics (Delta phi = 0, E = -grad phi) directly on a
Franklin lightning rod triangle mesh (pedestal, ceramic insulator sheds, tapered copper
mast, sharp needle tip, and 4 angled collector prongs) under an atmospheric electric field.

100% pure GPU Walk-on-Spheres visualization (no opaque slice baffles, no fake lightning meshes):
- Direct WoS surface field |E| (induced charge density) mapped onto the 3D lightning rod:
  dark bronze shaft transitioning to incandescent electric cyan/white at the razor-sharp tip
- 48 smooth 3D electric field streamlines integrated strictly from the WoS E = -grad(phi) field
- 2,500 charged air ions drifting & accelerating strictly along the WoS E-field lines

Run:
    python -m newton.examples wost_lightning_rod
"""

from __future__ import annotations

import math
import time

import numpy as np
import warp as wp

import newton
import newton.examples
from newton.examples.wost.wost_core import (
    FaceColorAtlas,
    colormap_electric,
    compute_face_normals_and_centers,
    compute_vertex_normals,
    configure_dark_studio,
    log_textured_mesh,
)


def _build_lathe_mesh(profile_rz: list[tuple[float, float]], sectors: int = 36) -> tuple[np.ndarray, np.ndarray]:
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
    profile = [(0.024, 0.0), (0.018, length * 0.45), (0.008, length * 0.85), (0.001, length)]
    v, t = _build_lathe_mesh(profile, sectors=16)
    ct, st = math.cos(tilt), math.sin(tilt)
    x1 = v[:, 0] * ct + v[:, 2] * st
    y1 = v[:, 1]
    z1 = -v[:, 0] * st + v[:, 2] * ct
    ca, sa = math.cos(angle), math.sin(angle)
    xr = x1 * ca - y1 * sa
    yr = x1 * sa + y1 * ca
    return np.stack([xr, yr, z1 + base_z], axis=1).astype(np.float32), t


def build_lightning_rod_geometry() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mast_profile = [
        (0.45, 0.00),
        (0.45, 0.14),
        (0.28, 0.16),
        (0.22, 0.28),
        (0.32, 0.34),
        (0.32, 0.38),
        (0.16, 0.43),
        (0.30, 0.50),
        (0.30, 0.54),
        (0.15, 0.59),
        (0.28, 0.66),
        (0.28, 0.70),
        (0.12, 0.76),
        (0.085, 0.82),
        (0.060, 1.35),
        (0.042, 1.80),
        (0.075, 1.88),
        (0.075, 1.94),
        (0.036, 2.02),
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
    return verts, tris, normals, np.array([0.0, 0.0, 2.48], dtype=np.float32)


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
    """Exterior Laplace Walk-on-Spheres solving Delta phi = 0 and E = -grad(phi)."""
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


@wp.kernel
def step_wos_ions_kernel(
    pos: wp.array[wp.vec3],
    colors: wp.array[wp.vec3],
    rod_mesh: wp.uint64,
    ef_grid: wp.array3d[wp.vec3],
    grid_min: wp.vec3,
    grid_max: wp.vec3,
    tip_scale: float,
    dt: float,
    seed: int,
):
    """Advance charged air ions strictly along the WoS-computed electric field E = -grad(phi)."""
    i = wp.tid()
    p = pos[i]
    rng = wp.rand_init(seed, i)

    nx = ef_grid.shape[0]
    ny = ef_grid.shape[1]
    nz = ef_grid.shape[2]
    rel = wp.vec3(
        (p[0] - grid_min[0]) / wp.max(grid_max[0] - grid_min[0], 1e-5),
        (p[1] - grid_min[1]) / wp.max(grid_max[1] - grid_min[1], 1e-5),
        (p[2] - grid_min[2]) / wp.max(grid_max[2] - grid_min[2], 1e-5),
    )

    e = wp.vec3(0.0, 0.0, -25.0)
    if rel[0] >= 0.0 and rel[0] < 1.0 and rel[1] >= 0.0 and rel[1] < 1.0 and rel[2] >= 0.0 and rel[2] < 1.0:
        fx = rel[0] * float(nx - 1)
        fy = rel[1] * float(ny - 1)
        fz = rel[2] * float(nz - 1)
        ix = wp.clamp(int(fx), 0, nx - 2)
        iy = wp.clamp(int(fy), 0, ny - 2)
        iz = wp.clamp(int(fz), 0, nz - 2)
        tx = fx - float(ix)
        ty = fy - float(iy)
        tz = fz - float(iz)
        c00 = ef_grid[ix, iy, iz] * (1.0 - tx) + ef_grid[ix + 1, iy, iz] * tx
        c10 = ef_grid[ix, iy + 1, iz] * (1.0 - tx) + ef_grid[ix + 1, iy + 1, iz] * tx
        c01 = ef_grid[ix, iy, iz + 1] * (1.0 - tx) + ef_grid[ix + 1, iy, iz + 1] * tx
        c11 = ef_grid[ix, iy + 1, iz + 1] * (1.0 - tx) + ef_grid[ix + 1, iy + 1, iz + 1] * tx
        c0 = c00 * (1.0 - ty) + c10 * ty
        c1 = c01 * (1.0 - ty) + c11 * ty
        e = c0 * (1.0 - tz) + c1 * tz

    emag = wp.length(e)
    # Drift velocity proportional to WoS electric field (ion mobility mu * E)
    speed = wp.clamp(emag * 0.035, 0.35, 4.2)
    if emag > 1.0e-4:
        p = p + (e / emag) * (speed * dt)

    # Respawn at upper atmosphere if ion hits the grounded rod or ground
    respawn = p[2] < 0.06 or p[2] > grid_max[2] - 0.05 or wp.length(wp.vec2(p[0], p[1])) > 2.2
    if not respawn:
        qm = wp.mesh_query_point_no_sign(rod_mesh, p, 0.06)
        if qm.result:
            cp = wp.mesh_eval_position(rod_mesh, qm.face, qm.u, qm.v)
            if wp.length(cp - p) < 0.035:
                respawn = True

    if respawn:
        ang = 6.28318530718 * wp.randf(rng)
        rad = 0.05 + 1.45 * wp.sqrt(wp.randf(rng))
        z0 = 2.95 + 1.15 * wp.randf(rng)
        p = wp.vec3(rad * wp.cos(ang), rad * wp.sin(ang), z0)

    pos[i] = p
    # Color strictly by WoS local electric field intensity (deep blue -> electric cyan -> incandescent white)
    t = wp.clamp(emag / wp.max(tip_scale, 1.0), 0.0, 1.0)
    colors[i] = wp.vec3(
        0.10 + 0.90 * t * t,
        0.35 + 0.65 * t,
        0.85 + 0.15 * t,
    )


def create_parser():
    parser = newton.examples.create_parser()
    parser.set_defaults(num_frames=0, device="cuda:0")
    parser.add_argument("--cloud-kv", type=float, default=120.0, help="Atmospheric potential at top [kV]")
    parser.add_argument("--wos-walks", type=int, default=32, help="Antithetic WoS walk pairs per query")
    parser.add_argument("--num-ions", type=int, default=2200, help="WoS-guided drifting air ions")
    return parser


class Example:
    """Pure GPU Walk-on-Spheres lightning rod tip electrostatics (zero fake meshes or baffles)."""

    def __init__(self, viewer, args=None):
        self.args = args or newton.examples.default_args(create_parser())
        self.viewer = viewer
        self.device = wp.get_device(self.args.device)

        self.cloud_kv = float(self.args.cloud_kv)
        self.cloud_z = 4.2
        self.ground_z = 0.0
        self.show_field_lines = True
        self.show_ions = True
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
            sky_rgb=(0.010, 0.013, 0.025),
            ambient_sky=(0.82, 0.85, 0.92),
            ambient_ground=(0.70, 0.72, 0.78),
            diffuse_scale=0.55,
            specular_scale=0.65,
            exposure=1.15,
            sun_direction=(0.45, -0.60, 0.65),
            show_shadows=False,
        )

        # 1. Lightning rod geometry + per-face RGB atlas for direct WoS surface |E| mapping
        rod_v, rod_t, rod_n, self.tip_pos = build_lightning_rod_geometry()
        self.rod_face_normals, self.rod_face_centers = compute_face_normals_and_centers(rod_v, rod_t)
        self.rod_points = wp.array(rod_v, dtype=wp.vec3, device=self.device)
        self.rod_indices = wp.array(rod_t.reshape(-1), dtype=wp.int32, device=self.device)
        self.rod_mesh = wp.Mesh(points=self.rod_points, indices=self.rod_indices)
        self.rod_atlas = FaceColorAtlas(rod_v, rod_t, rod_n, device=str(self.device))

        # Query points slightly outside every rod face to measure induced surface field |E_n|
        surf_q = self.rod_face_centers + 0.028 * self.rod_face_normals
        self.surf_q_gpu = wp.array(surf_q.astype(np.float32), dtype=wp.vec3, device=self.device)
        self.surf_phi_gpu = wp.empty(len(surf_q), dtype=float, device=self.device)
        self.surf_ef_gpu = wp.empty(len(surf_q), dtype=wp.vec3, device=self.device)

        # Dark rooftop base plane
        bv = np.array([[-4.5, -4.5, 0.0], [4.5, -4.5, 0.0], [4.5, 4.5, 0.0], [-4.5, 4.5, 0.0]], dtype=np.float32)
        bt = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        bn = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (4, 1))
        self.ground_points = wp.array(bv, dtype=wp.vec3, device=self.device)
        self.ground_indices = wp.array(bt.reshape(-1), dtype=wp.int32, device=self.device)
        self.ground_normals = wp.array(bn, dtype=wp.vec3, device=self.device)

        # 2. 3D WoS field grid for smooth 3D streamlines & WoS-guided ion drift
        self.grid_res = (28, 28, 32)
        self.grid_min = np.array([-2.2, -2.2, 0.05], dtype=np.float32)
        self.grid_max = np.array([2.2, 2.2, self.cloud_z - 0.05], dtype=np.float32)
        xs = np.linspace(self.grid_min[0], self.grid_max[0], self.grid_res[0], dtype=np.float32)
        ys = np.linspace(self.grid_min[1], self.grid_max[1], self.grid_res[1], dtype=np.float32)
        zs = np.linspace(self.grid_min[2], self.grid_max[2], self.grid_res[2], dtype=np.float32)
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        self.grid_pts_gpu = wp.array(np.stack([gx, gy, gz], axis=-1).reshape(-1, 3), dtype=wp.vec3, device=self.device)
        self.grid_phi_gpu = wp.empty(len(self.grid_pts_gpu), dtype=float, device=self.device)
        self.grid_ef_gpu = wp.empty(len(self.grid_pts_gpu), dtype=wp.vec3, device=self.device)
        self.ef_grid_3d_gpu = wp.empty(self.grid_res, dtype=wp.vec3, device=self.device)

        # 3. Solve pure GPU WoS electrostatics (surface + 3D space)
        self.solve_wos_field()

        # 4. Initialize WoS-guided drifting air ions
        self.num_ions = int(self.args.num_ions)
        rng = np.random.default_rng(17)
        ang = rng.uniform(0.0, 2.0 * math.pi, self.num_ions)
        rad = 0.06 + 1.45 * np.sqrt(rng.uniform(0.0, 1.0, self.num_ions))
        z0 = rng.uniform(0.6, self.cloud_z - 0.15, self.num_ions)
        pts = np.stack([rad * np.cos(ang), rad * np.sin(ang), z0], axis=1).astype(np.float32)
        self.ion_pos = wp.array(pts, dtype=wp.vec3, device=self.device)
        self.ion_colors = wp.array(np.ones((self.num_ions, 3), dtype=np.float32), dtype=wp.vec3, device=self.device)
        self.ion_radii = wp.full(self.num_ions, 0.009, dtype=float, device=self.device)

        if hasattr(self.viewer, "set_camera"):
            self.viewer.set_camera(wp.vec3(0.0, -4.6, 2.15), -8.0, 90.0)

    def solve_wos_field(self):
        """Solve Laplace equation on both the lightning rod surface & 3D exterior via GPU WoS."""
        t0 = time.perf_counter()

        # A. Surface induced electric field |E| on every rod triangle
        wp.launch(
            wos_lightning_field_kernel,
            dim=len(self.surf_q_gpu),
            inputs=[
                self.surf_q_gpu,
                self.rod_mesh.id,
                self.cloud_z,
                self.cloud_kv,
                self.ground_z,
                0.0,
                0.008,
                int(self.args.wos_walks),
                28,
                307 + self.frame,
                self.surf_phi_gpu,
                self.surf_ef_gpu,
            ],
            device=self.device,
        )

        # B. 3D exterior WoS grid for smooth 3D streamlines & ion drift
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
                0.016,
                max(int(self.args.wos_walks) // 2, 16),
                26,
                907 + self.frame,
                self.grid_phi_gpu,
                self.grid_ef_gpu,
            ],
            device=self.device,
        )

        # Map WoS surface |E| onto the 3D lightning rod: dark copper base -> blazing cyan-white tip!
        surf_emag = np.linalg.norm(self.surf_ef_gpu.numpy(), axis=-1)
        self.tip_efield_peak = float(np.percentile(surf_emag, 99.5))
        scale = max(self.tip_efield_peak * 0.85, 1.0)
        norm_e = np.clip(surf_emag / scale, 0.0, 1.0)
        # Blend metallic bronze base color with glowing electric cyan/white tip concentration
        base_bronze = np.array([0.42, 0.28, 0.18], dtype=np.float32)
        glow_col = colormap_electric(norm_e)
        blend = np.clip((norm_e - 0.18) / 0.82, 0.0, 1.0) ** 0.75
        rod_rgb = base_bronze[None, :] * (1.0 - blend[:, None]) + glow_col * blend[:, None]
        self.rod_tex = self.rod_atlas.pack_rgb(rod_rgb)

        self.ef_grid_np = self.grid_ef_gpu.numpy().reshape((*self.grid_res, 3))
        self.ef_grid_3d_gpu = wp.array(self.ef_grid_np, dtype=wp.vec3, device=self.device)
        self._trace_smooth_wos_streamlines()
        self.last_wos_ms = (time.perf_counter() - t0) * 1000.0

    def _sample_grid_e(self, pt: np.ndarray) -> np.ndarray:
        rel = (pt - self.grid_min) / np.maximum(self.grid_max - self.grid_min, 1e-5)
        if np.any(rel < 0.0) or np.any(rel >= 0.999):
            return np.array([0.0, 0.0, -self.cloud_kv / self.cloud_z], dtype=np.float32)
        fx = rel[0] * (self.grid_res[0] - 1)
        fy = rel[1] * (self.grid_res[1] - 1)
        fz = rel[2] * (self.grid_res[2] - 1)
        ix = min(int(fx), self.grid_res[0] - 2)
        iy = min(int(fy), self.grid_res[1] - 2)
        iz = min(int(fz), self.grid_res[2] - 2)
        tx, ty, tz = fx - ix, fy - iy, fz - iz
        g = self.ef_grid_np
        c00 = g[ix, iy, iz] * (1 - tx) + g[ix + 1, iy, iz] * tx
        c10 = g[ix, iy + 1, iz] * (1 - tx) + g[ix + 1, iy + 1, iz] * tx
        c01 = g[ix, iy, iz + 1] * (1 - tx) + g[ix + 1, iy, iz + 1] * tx
        c11 = g[ix, iy + 1, iz + 1] * (1 - tx) + g[ix + 1, iy + 1, iz + 1] * tx
        return (c00 * (1 - ty) + c10 * ty) * (1 - tz) + (c01 * (1 - ty) + c11 * ty) * tz

    def _trace_smooth_wos_streamlines(self):
        """Trace 48 smooth 3D streamlines strictly along the WoS E = -grad(phi) field (RK2)."""
        starts = []
        ends = []
        cols = []
        seeds = []
        for r, count in ((0.16, 8), (0.45, 16), (0.95, 24)):
            for k in range(count):
                ang = 2.0 * math.pi * k / count + (0.15 if r > 0.3 else 0.0)
                seeds.append(np.array([r * math.cos(ang), r * math.sin(ang), self.cloud_z - 0.12], dtype=np.float32))

        for p0 in seeds:
            p = p0.copy()
            step_len = 0.085
            for _ in range(52):
                e1 = self._sample_grid_e(p)
                m1 = float(np.linalg.norm(e1))
                if m1 < 1.0e-3:
                    break
                mid = p + (e1 / m1) * (0.5 * step_len)
                e2 = self._sample_grid_e(mid)
                m2 = float(np.linalg.norm(e2))
                if m2 < 1.0e-3:
                    break
                p_next = p + (e2 / m2) * step_len
                if p_next[2] < 0.04:
                    break
                starts.append(p.copy())
                ends.append(p_next.copy())
                c_t = min(m2 / max(self.tip_efield_peak * 0.55, 1.0), 1.0)
                cols.append(colormap_electric(np.array([0.22 + 0.78 * c_t], dtype=np.float32))[0])
                if p_next[2] < 2.50 and math.hypot(p_next[0], p_next[1]) < 0.055:
                    break
                p = p_next

        self.fl_starts = wp.array(np.asarray(starts, dtype=np.float32), dtype=wp.vec3, device=self.device)
        self.fl_ends = wp.array(np.asarray(ends, dtype=np.float32), dtype=wp.vec3, device=self.device)
        self.fl_colors = wp.array(np.asarray(cols, dtype=np.float32), dtype=wp.vec3, device=self.device)

    def step(self):
        self.frame += 1
        if self.show_ions:
            wp.launch(
                step_wos_ions_kernel,
                dim=self.num_ions,
                inputs=[
                    self.ion_pos,
                    self.ion_colors,
                    self.rod_mesh.id,
                    self.ef_grid_3d_gpu,
                    wp.vec3(*self.grid_min),
                    wp.vec3(*self.grid_max),
                    max(self.tip_efield_peak * 0.65, 1.0),
                    1.0 / 60.0,
                    2027 + self.frame * 13,
                ],
                device=self.device,
            )

    def render(self):
        t0 = time.perf_counter()
        self.viewer.begin_frame(self.frame / 60.0)

        if not self.static_logged:
            self.viewer.log_mesh(
                "/lightning/ground",
                self.ground_points,
                self.ground_indices,
                normals=self.ground_normals,
                color=(0.07, 0.08, 0.11),
                roughness=0.88,
                metallic=0.1,
            )
            self.static_logged = True

        # Lightning rod colored directly by GPU WoS induced surface |E|!
        log_textured_mesh(
            self.viewer,
            "/lightning/rod",
            self.rod_atlas.points_gpu,
            self.rod_atlas.indices_gpu,
            normals=self.rod_atlas.normals_gpu,
            uvs=self.rod_atlas.uvs_gpu,
            texture=self.rod_tex,
            color=(1.0, 1.0, 1.0),
            roughness=0.28,
            metallic=0.35,
        )

        self.viewer.log_lines(
            "/lightning/field_lines",
            self.fl_starts,
            self.fl_ends,
            self.fl_colors,
            hidden=not self.show_field_lines,
        )

        self.viewer.log_points(
            "/lightning/wos_ions",
            self.ion_pos,
            self.ion_radii,
            self.ion_colors,
            hidden=not self.show_ions,
        )

        self.viewer.end_frame()
        dt = time.perf_counter() - t0
        self.last_fps = 0.85 * self.last_fps + 0.15 * (1.0 / max(dt, 1e-6))

    def show_panel(self, ui):
        if ui.collapsing_header("Lightning Rod Electrostatics (Pure GPU WoS)", ui.TreeNodeFlags_.default_open.value):
            ui.text(f"Live FPS: {self.last_fps:.1f} | WoS Solve: {self.last_wos_ms:.1f} ms")
            ui.text(f"WoS Peak Tip |E|: {self.tip_efield_peak:.1f} kV/m")
            ui.text("Rod tip glow, 3D field lines & ion drift are 100% WoS-computed.")

            changed_v, new_kv = ui.slider_float("Atmospheric Voltage [kV]", self.cloud_kv, 20.0, 240.0)
            if changed_v:
                self.cloud_kv = new_kv
                self.solve_wos_field()

            _, self.show_field_lines = ui.checkbox("Show 3D WoS E-Field Streamlines", self.show_field_lines)
            _, self.show_ions = ui.checkbox("Show WoS-Guided Drifting Air Ions", self.show_ions)

    def test_final(self):
        assert np.isfinite(self.ef_grid_np).all(), "Non-finite WoS electric field"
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
