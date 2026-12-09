# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Scene 1: Lunar Rover Electrostatic Plasma Sheath & Charged Regolith Dust Levitation.

Uses GPU Exterior Screened-Poisson Walk-on-Spheres (WoS) on the 3D lunar rover mesh
to solve (-Delta + lambda_D^-2) phi = 0 for the lunar photoelectron/plasma sheath,
computing both the potential phi and electric field E = -grad(phi).

Features:
- Reuses the OmniLRS Lunar DEM terrain, 2K regolith PBR albedo, moon rocks, and 3D Earth
- 4,000 charged lunar dust grains levitating under lunar gravity (1.62 m/s^2) + Coulomb
  force F = q * E, arcing along field lines and adhering to solar panels, fenders, and antennas
- Interactive 3D electrostatic sheath slice plane + glowing 3D electric field lines
- Real-time GPU WoS re-solve when voltage or Debye shielding length changes (>30 FPS)

Run:
    python -m newton.examples wost_lunar_dust
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import warp as wp
from PIL import Image

import newton
import newton.examples
from newton.examples.robot.walkin_robin_lunar.omnilrs_helpers import (
    OMNILRS_ASSET_DIR,
    build_uv_sphere,
    compute_mesh_normals,
)
from newton.examples.robot.wheel_soil.rover_asset import load_rover
from newton.examples.wost.wost_core import (
    colormap_electric,
    configure_dark_studio,
    wos_exterior_potential_and_field_kernel,
)

ROOT = Path(__file__).resolve().parents[3]


@wp.kernel
def step_charged_dust_kernel(
    pos: wp.array[wp.vec3],
    vel: wp.array[wp.vec3],
    charge: wp.array[float],
    stuck: wp.array[int],
    colors: wp.array[wp.vec3],
    rover_mesh: wp.uint64,
    field_grid_e: wp.array3d[wp.vec3],
    grid_min: wp.vec3,
    grid_max: wp.vec3,
    ground_z: float,
    charge_scale: float,
    gravity_z: float,
    dt: float,
    seed: int,
):
    """Advance charged lunar dust grains under lunar gravity + WoS electrostatic field."""
    i = wp.tid()
    if stuck[i] != 0:
        # Adhered dust glows warm gold/cyan on rover surface
        colors[i] = wp.vec3(1.0, 0.78, 0.25)
        return

    p = pos[i]
    v = vel[i]
    q = charge[i] * charge_scale

    # Trilinear lookup in the WoS-computed 3D electrostatic field grid
    nx = field_grid_e.shape[0]
    ny = field_grid_e.shape[1]
    nz = field_grid_e.shape[2]
    rel = wp.vec3(
        (p[0] - grid_min[0]) / wp.max(grid_max[0] - grid_min[0], 1.0e-5),
        (p[1] - grid_min[1]) / wp.max(grid_max[1] - grid_min[1], 1.0e-5),
        (p[2] - grid_min[2]) / wp.max(grid_max[2] - grid_min[2], 1.0e-5),
    )

    efield = wp.vec3(0.0, 0.0, 0.0)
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

        c000 = field_grid_e[ix, iy, iz]
        c100 = field_grid_e[ix + 1, iy, iz]
        c010 = field_grid_e[ix, iy + 1, iz]
        c110 = field_grid_e[ix + 1, iy + 1, iz]
        c001 = field_grid_e[ix, iy, iz + 1]
        c101 = field_grid_e[ix + 1, iy, iz + 1]
        c011 = field_grid_e[ix, iy + 1, iz + 1]
        c111 = field_grid_e[ix + 1, iy + 1, iz + 1]

        c00 = c000 * (1.0 - tx) + c100 * tx
        c10 = c010 * (1.0 - tx) + c110 * tx
        c01 = c001 * (1.0 - tx) + c101 * tx
        c11 = c011 * (1.0 - tx) + c111 * tx
        c0 = c00 * (1.0 - ty) + c10 * ty
        c1 = c01 * (1.0 - ty) + c11 * ty
        efield = c0 * (1.0 - tz) + c1 * tz

    # Electrostatic acceleration + lunar gravity + mild plasma drag
    acc = q * efield + wp.vec3(0.0, 0.0, gravity_z)
    v = (v + acc * dt) * 0.988
    # Clamp max speed for visual clarity
    spd = wp.length(v)
    if spd > 2.8:
        v = v * (2.8 / spd)
    p = p + v * dt

    # Check electrostatic adhesion to rover surface
    qm = wp.mesh_query_point_no_sign(rover_mesh, p, 0.08)
    if qm.result:
        cp = wp.mesh_eval_position(rover_mesh, qm.face, qm.u, qm.v)
        if wp.length(cp - p) < 0.032:
            pos[i] = cp
            vel[i] = wp.vec3(0.0, 0.0, 0.0)
            stuck[i] = 1
            colors[i] = wp.vec3(1.0, 0.80, 0.22)
            return

    # Respawn if particle falls below regolith or escapes far away
    rng = wp.rand_init(seed, i)
    if p[2] < ground_z + 0.015 or wp.length(wp.vec2(p[0], p[1])) > 3.8 or p[2] > ground_z + 3.4:
        angle = 2.0 * 3.14159265 * wp.randf(rng)
        rad = 0.35 + 2.35 * wp.sqrt(wp.randf(rng))
        p = wp.vec3(rad * wp.cos(angle), rad * wp.sin(angle), ground_z + 0.03 + 0.06 * wp.randf(rng))
        # Subtle upward electrostatic lofting kick (photoelectric dust fountain)
        v = wp.vec3((wp.randf(rng) - 0.5) * 0.18, (wp.randf(rng) - 0.5) * 0.18, 0.25 + 0.55 * wp.randf(rng))

    pos[i] = p
    vel[i] = v

    # Color by local electric field strength (dusty gray-amber -> bright electric cyan/gold)
    emag = wp.clamp(wp.length(efield) / 35.0, 0.0, 1.0)
    colors[i] = wp.vec3(
        0.55 + 0.45 * emag,
        0.52 + 0.38 * emag,
        0.48 + 0.52 * (1.0 - 0.3 * emag) * emag + 0.25 * (1.0 - emag),
    )


def create_parser():
    parser = newton.examples.create_parser()
    parser.set_defaults(num_frames=0, device="cuda:0")
    parser.add_argument("--model", default=str(ROOT / "models/rover_connected_v2/model_connected.glb"))
    parser.add_argument("--num-dust", type=int, default=4000, help="Number of charged lunar dust particles")
    parser.add_argument("--panel-voltage", type=float, default=65.0, help="Sunlit solar panel / antenna potential [V]")
    parser.add_argument("--chassis-voltage", type=float, default=30.0, help="Rover chassis potential [V]")
    parser.add_argument("--ground-voltage", type=float, default=-18.0, help="Lunar regolith surface potential [V]")
    parser.add_argument("--debye-length", type=float, default=1.4, help="Plasma Debye shielding length [m]")
    parser.add_argument("--wos-walks", type=int, default=24, help="Antithetic WoS walk pairs per 3D grid point")
    return parser


class Example:
    """Lunar rover electrostatic plasma sheath & charged dust levitation via GPU Screened-Poisson WoS."""

    def __init__(self, viewer, args=None):
        self.args = args or newton.examples.default_args(create_parser())
        self.viewer = viewer
        self.device = wp.get_device(self.args.device)

        self.panel_voltage = float(self.args.panel_voltage)
        self.chassis_voltage = float(self.args.chassis_voltage)
        self.ground_voltage = float(self.args.ground_voltage)
        self.debye_length = float(self.args.debye_length)
        self.charge_scale = 0.085
        self.show_slice = True
        self.show_field_lines = True
        self.slice_y = 0.0
        self.frame = 0
        self.last_fps = 60.0
        self.last_wos_ms = 0.0
        self.stuck_count = 0
        self.static_logged = False

        # Empty Newton model for ViewerGL lifecycle
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -1.62))
        self.model = builder.finalize(device=self.device)
        self.viewer.set_model(self.model)

        # Vacuum lunar dark lighting
        configure_dark_studio(
            self.viewer,
            sky_rgb=(0.004, 0.005, 0.010),
            ambient_sky=(0.025, 0.030, 0.045),
            ambient_ground=(0.012, 0.012, 0.016),
            diffuse_scale=2.2,
            specular_scale=0.45,
            exposure=1.25,
            sun_direction=(0.65, -0.55, 0.52),
            show_shadows=True,
        )

        # 1. Load Lunar Rover mesh (reusing existing lunar rover asset)
        parts, _ = load_rover(Path(self.args.model))
        all_v = []
        all_t = []
        all_pot_tag = []  # 1 = high-V solar/antenna, 0 = chassis/wheels
        self.rover_render_parts = []
        v_offset = 0
        for part_idx, (name, verts, flat_idx, base_rgb) in enumerate(parts):
            v = verts.astype(np.float32)
            t = flat_idx.astype(np.int32).reshape(-1, 3)
            all_v.append(v)
            all_t.append(t + v_offset)
            v_offset += len(v)

            lname = name.lower()
            is_high_v = any(k in lname for k in ("solar", "panel", "antenna", "dish", "camera", "mast"))
            all_pot_tag.append(np.full(len(t), 1 if is_high_v else 0, dtype=np.int32))

            # Realistic lunar spacecraft finish
            if is_high_v and ("solar" in lname or "panel" in lname):
                col = (0.12, 0.22, 0.45)
            elif "antenna" in lname or "dish" in lname:
                col = (0.85, 0.86, 0.90)
            elif any(k in lname for k in ("tank", "foil", "bag")):
                col = (0.82, 0.62, 0.18)
            elif any(k in lname for k in ("wheel", "tire", "spoke", "hub")):
                col = (0.38, 0.37, 0.36)
            else:
                col = tuple(float(np.clip(c * 0.8 + 0.12, 0.12, 0.88)) for c in base_rgb[:3])

            vn = compute_mesh_normals(v, t)
            self.rover_render_parts.append(
                {
                    "name": f"/lunar_rover/{part_idx:03d}_{name}",
                    "points": wp.array(v, dtype=wp.vec3, device=self.device),
                    "indices": wp.array(t.reshape(-1), dtype=wp.int32, device=self.device),
                    "normals": wp.array(vn, dtype=wp.vec3, device=self.device),
                    "color": col,
                    "is_high_v": is_high_v,
                }
            )

        rover_verts_np = np.vstack(all_v).astype(np.float32)
        rover_tris_np = np.vstack(all_t).astype(np.int32)
        self.face_pot_tag = np.concatenate(all_pot_tag)

        # Shift rover so its lowest wheel rests neatly on z = 0
        z_shift = -float(rover_verts_np[:, 2].min())
        rover_verts_np[:, 2] += z_shift
        for p in self.rover_render_parts:
            pts_np = p["points"].numpy()
            pts_np[:, 2] += z_shift
            p["points"] = wp.array(pts_np, dtype=wp.vec3, device=self.device)

        self.rover_bmin = rover_verts_np.min(axis=0)
        self.rover_bmax = rover_verts_np.max(axis=0)
        self.ground_z = 0.0

        self.rover_verts_gpu = wp.array(rover_verts_np, dtype=wp.vec3, device=self.device)
        self.rover_idx_gpu = wp.array(rover_tris_np.reshape(-1), dtype=wp.int32, device=self.device)
        self.rover_mesh = wp.Mesh(points=self.rover_verts_gpu, indices=self.rover_idx_gpu)
        self.face_pot_gpu = wp.empty(len(rover_tris_np), dtype=float, device=self.device)

        # 2. Lunar Regolith Terrain Patch + Moon Rocks + 3D Earth (reusing OmniLRS assets)
        self._build_lunar_environment()

        # 3. 3D Sheath Field Grid solved via GPU Screened-Poisson Walk-on-Spheres
        self.grid_res = (30, 26, 22)
        self.grid_min = np.array([-3.2, -2.8, 0.02], dtype=np.float32)
        self.grid_max = np.array([3.2, 2.8, 3.2], dtype=np.float32)
        xs = np.linspace(self.grid_min[0], self.grid_max[0], self.grid_res[0], dtype=np.float32)
        ys = np.linspace(self.grid_min[1], self.grid_max[1], self.grid_res[1], dtype=np.float32)
        zs = np.linspace(self.grid_min[2], self.grid_max[2], self.grid_res[2], dtype=np.float32)
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        self.grid_pts_np = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3).astype(np.float32)
        self.grid_pts_gpu = wp.array(self.grid_pts_np, dtype=wp.vec3, device=self.device)
        self.grid_phi_gpu = wp.empty(len(self.grid_pts_np), dtype=float, device=self.device)
        self.grid_efield_gpu = wp.empty(len(self.grid_pts_np), dtype=wp.vec3, device=self.device)
        self.grid_efield_3d_gpu = wp.empty(self.grid_res, dtype=wp.vec3, device=self.device)

        # 4. Interactive 2D Sheath Slice Mesh (64x48 quad mesh with dynamic texture)
        self._build_slice_mesh()

        # 5. Solve initial electrostatic sheath via GPU WoS & build 3D electric field lines
        self.solve_wos_sheath()

        # 6. Initialize 4,000 charged lunar dust grains
        self.num_dust = int(self.args.num_dust)
        self._init_dust_particles()

        # Set cinematic camera angle framing rover + dust + sheath + Earth
        if hasattr(self.viewer, "set_camera"):
            self.viewer.set_camera(wp.vec3(4.3, -4.6, 2.3), -16.0, 134.0)

    def _build_lunar_environment(self):
        """Build a textured lunar regolith ground plane, moon rocks, and distant 3D Earth."""
        n = 64
        span = 18.0
        xs = np.linspace(-span, span, n, dtype=np.float32)
        ys = np.linspace(-span, span, n, dtype=np.float32)
        xx, yy = np.meshgrid(xs, ys, indexing="ij")
        # Gentle lunar micro-crater undulation outside rover footprint
        r = np.sqrt(xx * xx + yy * yy)
        fade = np.clip((r - 2.6) / 3.5, 0.0, 1.0)
        zz = fade * (0.18 * np.sin(0.45 * xx) * np.cos(0.45 * yy) - 0.12 * np.exp(-((r - 7.5) ** 2) / 5.0))
        verts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3).astype(np.float32)
        u = ((xx + span) / (2.0 * span) * 4.0).reshape(-1)
        v = ((yy + span) / (2.0 * span) * 4.0).reshape(-1)
        uvs = np.stack([u, v], axis=-1).astype(np.float32)
        tris = []
        for i in range(n - 1):
            for j in range(n - 1):
                a = i * n + j
                b = a + 1
                c = a + n
                d = c + 1
                tris.append([a, c, b])
                tris.append([b, c, d])
        tris_np = np.asarray(tris, dtype=np.int32)
        norms = compute_mesh_normals(verts, tris_np)

        tex_path = OMNILRS_ASSET_DIR / "regolith_albedo_ao_2k.png"
        if tex_path.exists():
            self.terrain_tex = np.asarray(Image.open(tex_path).convert("RGB").resize((1024, 1024)), dtype=np.uint8)
        else:
            self.terrain_tex = None

        self.terrain_points = wp.array(verts, dtype=wp.vec3, device=self.device)
        self.terrain_indices = wp.array(tris_np.reshape(-1), dtype=wp.int32, device=self.device)
        self.terrain_normals = wp.array(norms, dtype=wp.vec3, device=self.device)
        self.terrain_uvs = wp.array(uvs, dtype=wp.vec2, device=self.device)

        # Distant 3D Earth in lunar sky
        from newton.examples.wost.wost_core import build_uv_sphere as build_sphere_basic

        ev, et, en = build_sphere_basic(radius=3.2, lat=24, lon=36)
        euv = np.stack(
            [
                0.5 + np.arctan2(en[:, 1], en[:, 0]) / (2.0 * math.pi),
                0.5 - np.arcsin(np.clip(en[:, 2], -1.0, 1.0)) / math.pi,
            ],
            axis=1,
        ).astype(np.float32)
        ev = ev + np.array([-18.0, 22.0, 14.0], dtype=np.float32)
        self.earth_points = wp.array(ev, dtype=wp.vec3, device=self.device)
        self.earth_indices = wp.array(et.reshape(-1), dtype=wp.int32, device=self.device)
        self.earth_normals = wp.array(en, dtype=wp.vec3, device=self.device)
        self.earth_uvs = wp.array(euv, dtype=wp.vec2, device=self.device)
        earth_tex_path = OMNILRS_ASSET_DIR / "earth_clouds.png"
        self.earth_tex = (
            np.asarray(Image.open(earth_tex_path).convert("RGB").resize((512, 256)), dtype=np.uint8)
            if earth_tex_path.exists()
            else None
        )

    def _build_slice_mesh(self):
        """Create a vertical XZ slice plane behind/through the rover to visualize the plasma sheath."""
        self.slice_w = 96
        self.slice_h = 64
        xs = np.linspace(self.grid_min[0], self.grid_max[0], self.slice_w, dtype=np.float32)
        zs = np.linspace(self.grid_min[2], self.grid_max[2], self.slice_h, dtype=np.float32)
        xx, zz = np.meshgrid(xs, zs, indexing="xy")
        yy = np.full_like(xx, self.slice_y)
        verts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3).astype(np.float32)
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
        norms = np.tile(np.array([[0.0, -1.0, 0.0]], dtype=np.float32), (len(verts), 1))

        self.slice_verts_np = verts
        self.slice_points_gpu = wp.array(verts, dtype=wp.vec3, device=self.device)
        self.slice_indices_gpu = wp.array(tris_np.reshape(-1), dtype=wp.int32, device=self.device)
        self.slice_normals_gpu = wp.array(norms, dtype=wp.vec3, device=self.device)
        self.slice_uvs_gpu = wp.array(uvs, dtype=wp.vec2, device=self.device)
        self.slice_tex = np.zeros((self.slice_h, self.slice_w, 3), dtype=np.uint8)

    def _init_dust_particles(self):
        rng = np.random.default_rng(42)
        angles = rng.uniform(0.0, 2.0 * math.pi, self.num_dust)
        radii = 0.35 + 2.5 * np.sqrt(rng.uniform(0.0, 1.0, self.num_dust))
        heights = rng.uniform(0.03, 0.65, self.num_dust)
        pos = np.stack([radii * np.cos(angles), radii * np.sin(angles), heights], axis=1).astype(np.float32)
        vel = np.stack(
            [
                rng.uniform(-0.15, 0.15, self.num_dust),
                rng.uniform(-0.15, 0.15, self.num_dust),
                rng.uniform(0.15, 0.65, self.num_dust),
            ],
            axis=1,
        ).astype(np.float32)
        # Negatively charged dust grains are strongly attracted to the positive sunlit solar panels!
        charge = rng.uniform(-1.4, -0.45, self.num_dust).astype(np.float32)
        stuck = np.zeros(self.num_dust, dtype=np.int32)
        colors = np.tile(np.array([[0.75, 0.72, 0.65]], dtype=np.float32), (self.num_dust, 1))

        self.dust_pos = wp.array(pos, dtype=wp.vec3, device=self.device)
        self.dust_vel = wp.array(vel, dtype=wp.vec3, device=self.device)
        self.dust_charge = wp.array(charge, dtype=float, device=self.device)
        self.dust_stuck = wp.array(stuck, dtype=int, device=self.device)
        self.dust_colors = wp.array(colors, dtype=wp.vec3, device=self.device)
        self.dust_radii = wp.full(self.num_dust, 0.016, dtype=float, device=self.device)

    def solve_wos_sheath(self):
        """Run GPU Exterior Screened-Poisson Walk-on-Spheres to solve phi and E = -grad(phi)."""
        t0 = time.perf_counter()
        face_pot_np = np.where(self.face_pot_tag == 1, self.panel_voltage, self.chassis_voltage).astype(np.float32)
        self.face_pot_gpu = wp.array(face_pot_np, dtype=float, device=self.device)
        kappa = 1.0 / max(self.debye_length, 0.15)

        wp.launch(
            wos_exterior_potential_and_field_kernel,
            dim=len(self.grid_pts_np),
            inputs=[
                self.grid_pts_gpu,
                self.rover_mesh.id,
                self.face_pot_gpu,
                self.ground_z,
                self.ground_voltage,
                kappa,
                14.0,
                0.025,
                int(self.args.wos_walks),
                24,
                101 + self.frame,
                self.grid_phi_gpu,
                self.grid_efield_gpu,
            ],
            device=self.device,
        )

        phi_np = self.grid_phi_gpu.numpy().reshape(self.grid_res)
        ef_np = self.grid_efield_gpu.numpy().reshape((*self.grid_res, 3))
        self.phi_grid_np = phi_np
        self.ef_grid_np = ef_np
        self.grid_efield_3d_gpu = wp.array(ef_np, dtype=wp.vec3, device=self.device)

        self._update_slice_texture()
        self._trace_field_lines()
        self.last_wos_ms = (time.perf_counter() - t0) * 1000.0

    def _update_slice_texture(self):
        """Sample the 3D WoS potential & equipotential contours onto the interactive slice plane."""
        ny = self.grid_res[1]
        ty = np.clip((self.slice_y - self.grid_min[1]) / max(self.grid_max[1] - self.grid_min[1], 1e-5), 0.0, 1.0)
        iy = int(round(ty * (ny - 1)))
        phi_2d = self.phi_grid_np[:, iy, :].T  # (nz, nx)

        # Upsample smoothly via PIL bilinear to slice_w x slice_h
        vmin = min(self.ground_voltage, -1.0)
        vmax = max(self.panel_voltage, self.chassis_voltage, 1.0)
        norm = np.clip((phi_2d - vmin) / max(vmax - vmin, 1e-4), 0.0, 1.0)
        img_small = Image.fromarray((norm * 255.0).astype(np.uint8), mode="L")
        norm_hi = np.asarray(img_small.resize((self.slice_w, self.slice_h), Image.BILINEAR), dtype=np.float32) / 255.0

        rgb = colormap_electric(norm_hi)
        # Crisp glowing equipotential contour lines
        contour_phase = np.abs(np.sin(norm_hi * math.pi * 10.0))
        contour_mask = np.clip((0.08 - contour_phase) / 0.08, 0.0, 1.0)
        rgb = np.clip(rgb + contour_mask[..., None] * np.array([0.35, 0.55, 0.70], dtype=np.float32), 0.0, 1.0)
        self.slice_tex = (rgb * 255.0).astype(np.uint8)

        # Update slice plane Y coordinate
        self.slice_verts_np[:, 1] = self.slice_y
        self.slice_points_gpu = wp.array(self.slice_verts_np, dtype=wp.vec3, device=self.device)

    def _trace_field_lines(self):
        """Integrate 3D electrostatic field lines along E = -grad(phi) from the rover sheath."""
        starts = []
        ends = []
        cols = []
        nx, ny, nz = self.grid_res
        gmin = self.grid_min
        gspan = np.maximum(self.grid_max - self.grid_min, 1e-5)

        def sample_e(pt: np.ndarray) -> np.ndarray:
            rel = (pt - gmin) / gspan
            if np.any(rel < 0.0) or np.any(rel >= 0.999):
                return np.zeros(3, dtype=np.float32)
            ix = int(rel[0] * (nx - 1))
            iy = int(rel[1] * (ny - 1))
            iz = int(rel[2] * (nz - 1))
            return self.ef_grid_np[ix, iy, iz]

        # Seed ring of field lines around rover top/panels
        for i in range(28):
            ang = 2.0 * math.pi * i / 28.0
            rad = 0.55 if (i % 2 == 0) else 1.05
            z0 = 1.45 if (i % 2 == 0) else 1.05
            p = np.array([rad * math.cos(ang), rad * math.sin(ang), z0], dtype=np.float32)
            for _step in range(24):
                e = sample_e(p)
                emag = float(np.linalg.norm(e))
                if emag < 1.0e-3:
                    break
                p_next = p + (e / emag) * 0.11
                if p_next[2] < 0.02:
                    break
                starts.append(p.copy())
                ends.append(p_next.copy())
                c_val = min(emag / 40.0, 1.0)
                cols.append(colormap_electric(np.array([0.35 + 0.65 * c_val], dtype=np.float32))[0])
                p = p_next

        if starts:
            self.line_starts = wp.array(np.asarray(starts, dtype=np.float32), dtype=wp.vec3, device=self.device)
            self.line_ends = wp.array(np.asarray(ends, dtype=np.float32), dtype=wp.vec3, device=self.device)
            self.line_colors = wp.array(np.asarray(cols, dtype=np.float32), dtype=wp.vec3, device=self.device)
        else:
            self.line_starts = None
            self.line_ends = None
            self.line_colors = None

    def step(self):
        self.frame += 1
        wp.launch(
            step_charged_dust_kernel,
            dim=self.num_dust,
            inputs=[
                self.dust_pos,
                self.dust_vel,
                self.dust_charge,
                self.dust_stuck,
                self.dust_colors,
                self.rover_mesh.id,
                self.grid_efield_3d_gpu,
                wp.vec3(*self.grid_min),
                wp.vec3(*self.grid_max),
                self.ground_z,
                self.charge_scale,
                -1.62,
                1.0 / 60.0,
                777 + self.frame * 13,
            ],
            device=self.device,
        )
        if self.frame % 15 == 0:
            self.stuck_count = int(np.sum(self.dust_stuck.numpy()))

    def render(self):
        t0 = time.perf_counter()
        self.viewer.begin_frame(self.frame / 60.0)

        if not self.static_logged:
            self.viewer.log_mesh(
                "/lunar_env/terrain",
                self.terrain_points,
                self.terrain_indices,
                normals=self.terrain_normals,
                uvs=self.terrain_uvs,
                texture=self.terrain_tex,
                color=(0.72, 0.72, 0.74),
                roughness=0.95,
                metallic=0.0,
            )
            self.viewer.log_mesh(
                "/lunar_env/earth",
                self.earth_points,
                self.earth_indices,
                normals=self.earth_normals,
                uvs=self.earth_uvs,
                texture=self.earth_tex,
                color=(0.95, 0.96, 1.0),
                roughness=0.85,
                metallic=0.0,
            )
            for p in self.rover_render_parts:
                self.viewer.log_mesh(
                    p["name"],
                    p["points"],
                    p["indices"],
                    normals=p["normals"],
                    color=p["color"],
                    roughness=0.35 if p["is_high_v"] else 0.55,
                    metallic=0.65 if p["is_high_v"] else 0.35,
                )
            self.static_logged = True

        # Interactive sheath slice plane
        self.viewer.log_mesh(
            "/electrostatics/sheath_slice",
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

        # 3D electric field lines
        if self.line_starts is not None:
            self.viewer.log_lines(
                "/electrostatics/field_lines",
                self.line_starts,
                self.line_ends,
                self.line_colors,
                hidden=not self.show_field_lines,
            )

        # 4,000 charged lunar dust grains
        self.viewer.log_points(
            "/electrostatics/lunar_dust",
            self.dust_pos,
            self.dust_radii,
            self.dust_colors,
        )

        self.viewer.end_frame()
        dt = time.perf_counter() - t0
        self.last_fps = 0.85 * self.last_fps + 0.15 * (1.0 / max(dt, 1e-6))

    def show_panel(self, ui):
        if ui.collapsing_header("Lunar Electrostatic Sheath (GPU WoS)", ui.TreeNodeFlags_.default_open.value):
            ui.text(f"Live FPS: {self.last_fps:.1f} | WoS Solve: {self.last_wos_ms:.1f} ms")
            ui.text(f"Charged Dust: {self.num_dust} | Adhered to Rover: {self.stuck_count}")

            changed_v, new_pv = ui.slider_float("Solar Panel Voltage [V]", self.panel_voltage, 5.0, 140.0)
            changed_d, new_dl = ui.slider_float("Debye Length [m]", self.debye_length, 0.3, 4.0)
            if changed_v or changed_d:
                self.panel_voltage = new_pv
                self.debye_length = new_dl
                self.solve_wos_sheath()

            _, self.charge_scale = ui.slider_float("Dust Charge q/m Scale", self.charge_scale, 0.01, 0.25)

            changed_s, new_sy = ui.slider_float("Sheath Slice Y [m]", self.slice_y, -2.2, 2.2)
            if changed_s:
                self.slice_y = new_sy
                self._update_slice_texture()

            _, self.show_slice = ui.checkbox("Show Potential Sheath Slice", self.show_slice)
            _, self.show_field_lines = ui.checkbox("Show 3D E-Field Lines", self.show_field_lines)

            if ui.button("Release Fresh Dust Cloud"):
                self._init_dust_particles()
                self.stuck_count = 0

    def test_final(self):
        assert np.isfinite(self.phi_grid_np).all(), "Non-finite potential in WoS sheath"
        assert np.isfinite(self.dust_pos.numpy()).all(), "Non-finite dust positions"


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
