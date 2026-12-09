# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Scene 6 (Mode B): 3D Porous Medium / Hydrogel Filter Dual-Color Dye Diffusion via GPU WoS.

Models a 3D porous filter chamber packed with 44 impermeable solid silica beads.
The left reservoir is immersed in Crimson Red dye (Dirichlet c=0) and the right
reservoir in Electric Azure Blue dye (Dirichlet c=1). All 44 internal solid beads
and the outer chamber walls act as reflecting Neumann boundaries (dn c = 0).

Features:
- Genuine 3D Walk-on-Spheres (WoS) with Neumann reflection on 44 spherical pore obstacles
- Interactive 3D slice plane (slide along Z or Y) showing Red -> Violet-Purple -> Blue
  dye mixing tortuously through the 3D pores, with crisp pore silhouettes & iso-contours
- 2,000 diffusing 3D Brownian dye micro-particles weaving around the solid beads
- Live controls to slide the 3D cross-section, switch slice axis, or regenerate pores (>40 FPS)

Run:
    python -m newton.examples wost_porous_dye
"""

from __future__ import annotations

import math
import time

import numpy as np
import warp as wp

import newton
import newton.examples
from newton.examples.wost.wost_core import (
    build_uv_sphere,
    colormap_dye_red_blue,
    compute_vertex_normals,
    configure_dark_studio,
    log_textured_mesh,
    sample_unit_sphere,
)


@wp.kernel
def wos_porous_3d_diffusion_kernel(
    query_points: wp.array[wp.vec3],
    beads: wp.array[wp.vec4],  # (cx, cy, cz, radius)
    box_half: wp.vec3,
    eps: float,
    walks_per_frame: int,
    max_steps: int,
    seed: int,
    accum_c: wp.array[float],
    accum_cnt: wp.array[int],
    out_pore_mask: wp.array[int],
):
    """3D Walk-on-Spheres solving -Delta c = 0 in a porous medium with reflecting Neumann beads."""
    tid = wp.tid()
    if tid >= query_points.shape[0]:
        return

    p0 = query_points[tid]
    n_b = beads.shape[0]

    # Check if query point lies inside an impermeable solid bead
    for k in range(n_b):
        b = beads[k]
        d = wp.length(p0 - wp.vec3(b[0], b[1], b[2]))
        if d < b[3]:
            out_pore_mask[tid] = 0
            return

    out_pore_mask[tid] = 1
    rng = wp.rand_init(seed, tid)
    c_sum = float(0.0)

    for _w in range(walks_per_frame):
        x = p0
        val = float(0.5)
        for _s in range(max_steps):
            # Distance to Left Red (x = -hx) and Right Blue (x = +hx) Dirichlet dye reservoirs
            d_left = x[0] + box_half[0]
            d_right = box_half[0] - x[0]
            if d_left < eps:
                val = 0.0
                break
            if d_right < eps:
                val = 1.0
                break

            # Distance to impermeable Y and Z outer walls (Neumann reflecting)
            d_y0 = x[1] + box_half[1]
            d_y1 = box_half[1] - x[1]
            d_z0 = x[2] + box_half[2]
            d_z1 = box_half[2] - x[2]

            # Reflect if touching outer Y/Z walls
            if d_y0 < eps:
                x = wp.vec3(x[0], -box_half[1] + 2.0 * eps, x[2])
                continue
            if d_y1 < eps:
                x = wp.vec3(x[0], box_half[1] - 2.0 * eps, x[2])
                continue
            if d_z0 < eps:
                x = wp.vec3(x[0], x[1], -box_half[2] + 2.0 * eps)
                continue
            if d_z1 < eps:
                x = wp.vec3(x[0], x[1], box_half[2] - 2.0 * eps)
                continue

            # Nearest impermeable bead distance + normal reflection
            min_d = wp.min(wp.min(d_left, d_right), wp.min(wp.min(d_y0, d_y1), wp.min(d_z0, d_z1)))
            hit_bead = int(-1)
            for k in range(n_b):
                b = beads[k]
                c_b = wp.vec3(b[0], b[1], b[2])
                dist_b = wp.length(x - c_b) - b[3]
                if dist_b < eps:
                    hit_bead = k
                    break
                if dist_b < min_d:
                    min_d = dist_b

            if hit_bead >= 0:
                b = beads[hit_bead]
                c_b = wp.vec3(b[0], b[1], b[2])
                n_out = x - c_b
                n_len = wp.length(n_out)
                if n_len > 1.0e-6:
                    n_out = n_out / n_len
                else:
                    n_out = sample_unit_sphere(rng)
                # Neumann reflection off the spherical bead back into the pore fluid
                x = c_b + (b[3] + 2.2 * eps) * n_out
                continue

            # Safe 3D Walk-on-Spheres jump!
            R = wp.max(min_d, eps)
            x = x + R * sample_unit_sphere(rng)

        c_sum = c_sum + val

    accum_c[tid] = accum_c[tid] + c_sum
    accum_cnt[tid] = accum_cnt[tid] + walks_per_frame


@wp.kernel
def step_brownian_dye_particles_kernel(
    pos: wp.array[wp.vec3],
    colors: wp.array[wp.vec3],
    beads: wp.array[wp.vec4],
    box_half: wp.vec3,
    step_sigma: float,
    seed: int,
):
    """Animate 3D Brownian diffusing dye molecules weaving through the porous beads."""
    i = wp.tid()
    p = pos[i]
    rng = wp.rand_init(seed, i)

    d = sample_unit_sphere(rng)
    p = p + step_sigma * d

    # Keep inside porous chamber
    p = wp.vec3(
        wp.clamp(p[0], -box_half[0] + 0.02, box_half[0] - 0.02),
        wp.clamp(p[1], -box_half[1] + 0.02, box_half[1] - 0.02),
        wp.clamp(p[2], -box_half[2] + 0.02, box_half[2] - 0.02),
    )

    # Push out of impermeable solid beads
    n_b = beads.shape[0]
    for k in range(n_b):
        b = beads[k]
        c_b = wp.vec3(b[0], b[1], b[2])
        diff = p - c_b
        dist = wp.length(diff)
        min_r = b[3] + 0.015
        if dist < min_r and dist > 1.0e-5:
            p = c_b + min_r * (diff / dist)

    pos[i] = p
    t = wp.clamp((p[0] + box_half[0]) / (2.0 * box_half[0]), 0.0, 1.0)
    # Red (0) -> Glowing Purple (0.5) -> Electric Blue (1)
    cr = 0.95 * (1.0 - t) + 0.08 * t
    cg = 0.16 * (1.0 - 0.5 * wp.abs(2.0 * t - 1.0)) + 0.48 * t * t
    cb = 0.22 * (1.0 - t) + 0.98 * t
    colors[i] = wp.vec3(cr, cg, cb)


def generate_porous_beads(box_half: np.ndarray, count: int = 44, seed: int = 123) -> np.ndarray:
    """Generate non-overlapping 3D solid beads inside the porous filter chamber."""
    rng = np.random.default_rng(seed)
    beads = []
    for _ in range(count * 30):
        if len(beads) >= count:
            break
        r = float(rng.uniform(0.085, 0.155))
        cx = float(rng.uniform(-box_half[0] + r + 0.10, box_half[0] - r - 0.10))
        cy = float(rng.uniform(-box_half[1] + r + 0.03, box_half[1] - r - 0.03))
        cz = float(rng.uniform(-box_half[2] + r + 0.03, box_half[2] - r - 0.03))
        ok = True
        for bx, by, bz, br in beads:
            if math.sqrt((cx - bx) ** 2 + (cy - by) ** 2 + (cz - bz) ** 2) < (r + br + 0.035):
                ok = False
                break
        if ok:
            beads.append([cx, cy, cz, r])
    return np.asarray(beads, dtype=np.float32)


def create_parser():
    parser = newton.examples.create_parser()
    parser.set_defaults(num_frames=0, device="cuda:0")
    parser.add_argument("--num-beads", type=int, default=44, help="Number of 3D impermeable solid pore beads")
    parser.add_argument("--num-particles", type=int, default=1800, help="Animated 3D Brownian dye particles")
    return parser


class Example:
    """3D porous medium dual-color dye diffusion solved via GPU Walk-on-Spheres with Neumann beads."""

    def __init__(self, viewer, args=None):
        self.args = args or newton.examples.default_args(create_parser())
        self.viewer = viewer
        self.device = wp.get_device(self.args.device)

        self.box_half = np.array([0.90, 0.55, 0.55], dtype=np.float32)
        self.pore_seed = 123
        self.slice_axis = 0  # 0 = Horizontal XY slice (move Z), 1 = Vertical XZ slice (move Y)
        self.slice_pos = 0.0
        self.show_beads = True
        self.show_particles = True
        self.show_contours = True
        self.frame = 0
        self.spp = 0
        self.max_spp = 128
        self.last_fps = 60.0
        self.static_logged = False

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        self.model = builder.finalize(device=self.device)
        self.viewer.set_model(self.model)

        configure_dark_studio(
            self.viewer,
            sky_rgb=(0.012, 0.014, 0.024),
            ambient_sky=(0.82, 0.84, 0.88),
            ambient_ground=(0.75, 0.78, 0.82),
            diffuse_scale=0.38,
            specular_scale=0.50,
            exposure=1.15,
            show_shadows=False,
        )

        # Build chamber wireframe + Red/Blue reservoir end plates
        self._build_chamber_frame()

        # Generate 3D porous beads & unit sphere instancer mesh
        sv, st, sn = build_uv_sphere(radius=1.0, lat=14, lon=20)
        self.unit_sphere_pts = wp.array(sv, dtype=wp.vec3, device=self.device)
        self.unit_sphere_idx = wp.array(st.reshape(-1), dtype=wp.int32, device=self.device)
        self.unit_sphere_nrm = wp.array(sn, dtype=wp.vec3, device=self.device)
        self._rebuild_beads(self.pore_seed)

        # Interactive high-res 3D cross-section slice (160x104)
        self.slice_w = 160
        self.slice_h = 104
        n_q = self.slice_w * self.slice_h
        self.accum_c_gpu = wp.zeros(n_q, dtype=float, device=self.device)
        self.accum_cnt_gpu = wp.zeros(n_q, dtype=int, device=self.device)
        self.pore_mask_gpu = wp.zeros(n_q, dtype=int, device=self.device)
        self.slice_tex = np.zeros((self.slice_h, self.slice_w, 3), dtype=np.uint8)
        self._rebuild_slice_geometry()

        # 3D Brownian diffusing dye molecules
        self.num_particles = int(self.args.num_particles)
        self._init_dye_particles()

        if hasattr(self.viewer, "set_camera"):
            self.viewer.set_camera(wp.vec3(0.0, -2.25, 1.45), -32.0, 90.0)

    def _build_chamber_frame(self):
        hx, hy, hz = self.box_half
        # 12 glowing edges of the porous filter glass chamber
        corners = np.array(
            [
                [-hx, -hy, -hz],
                [hx, -hy, -hz],
                [hx, hy, -hz],
                [-hx, hy, -hz],
                [-hx, -hy, hz],
                [hx, -hy, hz],
                [hx, hy, hz],
                [-hx, hy, hz],
            ],
            dtype=np.float32,
        )
        edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
        s = np.asarray([corners[a] for a, _ in edges], dtype=np.float32)
        e = np.asarray([corners[b] for _, b in edges], dtype=np.float32)
        c = np.tile(np.array([[0.45, 0.52, 0.65]], dtype=np.float32), (len(edges), 1))
        self.frame_starts = wp.array(s, dtype=wp.vec3, device=self.device)
        self.frame_ends = wp.array(e, dtype=wp.vec3, device=self.device)
        self.frame_colors = wp.array(c, dtype=wp.vec3, device=self.device)

        # Left Crimson Red reservoir plate (x = -hx - 0.02) & Right Electric Blue reservoir plate (x = +hx + 0.02)
        def make_plate(x_val: float):
            v = np.array(
                [
                    [x_val, -hy, -hz],
                    [x_val, hy, -hz],
                    [x_val, hy, hz],
                    [x_val, -hy, hz],
                ],
                dtype=np.float32,
            )
            t = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
            n = compute_vertex_normals(v, t)
            return (
                wp.array(v, dtype=wp.vec3, device=self.device),
                wp.array(t.reshape(-1), dtype=wp.int32, device=self.device),
                wp.array(n, dtype=wp.vec3, device=self.device),
            )

        self.red_plate = make_plate(-hx - 0.018)
        self.blue_plate = make_plate(hx + 0.018)

    def _rebuild_beads(self, seed: int):
        self.beads_np = generate_porous_beads(self.box_half, count=int(self.args.num_beads), seed=seed)
        self.beads_gpu = wp.array(self.beads_np, dtype=wp.vec4, device=self.device)
        n = len(self.beads_np)
        xforms = [wp.transform(wp.vec3(float(b[0]), float(b[1]), float(b[2])), wp.quat_identity()) for b in self.beads_np]
        scales = [wp.vec3(float(b[3]), float(b[3]), float(b[3])) for b in self.beads_np]
        # Sleek matte silica/ceramic bead color
        colors = [wp.vec3(0.28, 0.30, 0.36) for _ in range(n)]
        mats = [wp.vec4(0.55, 0.15, 0.0, 1.0) for _ in range(n)]
        self.bead_xforms = wp.array(xforms, dtype=wp.transform, device=self.device)
        self.bead_scales = wp.array(scales, dtype=wp.vec3, device=self.device)
        self.bead_colors = wp.array(colors, dtype=wp.vec3, device=self.device)
        self.bead_mats = wp.array(mats, dtype=wp.vec4, device=self.device)

    def _rebuild_slice_geometry(self):
        hx, hy, hz = self.box_half
        xs = np.linspace(-hx + 0.005, hx - 0.005, self.slice_w, dtype=np.float32)
        if self.slice_axis == 0:
            # Horizontal XY slice at z = slice_pos
            ys = np.linspace(-hy + 0.005, hy - 0.005, self.slice_h, dtype=np.float32)
            xx, yy = np.meshgrid(xs, ys, indexing="xy")
            zz = np.full_like(xx, self.slice_pos)
            nrm = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
        else:
            # Vertical XZ slice at y = slice_pos
            zs = np.linspace(-hz + 0.005, hz - 0.005, self.slice_h, dtype=np.float32)
            xx, zz = np.meshgrid(xs, zs, indexing="xy")
            yy = np.full_like(xx, self.slice_pos)
            nrm = np.array([[0.0, -1.0, 0.0]], dtype=np.float32)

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
        norms = np.tile(nrm, (len(verts), 1))

        self.slice_pts = wp.array(verts, dtype=wp.vec3, device=self.device)
        self.slice_idx = wp.array(tris_np.reshape(-1), dtype=wp.int32, device=self.device)
        self.slice_nrm = wp.array(norms, dtype=wp.vec3, device=self.device)
        self.slice_uvs = wp.array(uvs, dtype=wp.vec2, device=self.device)

        self.accum_c_gpu.zero_()
        self.accum_cnt_gpu.zero_()
        self.spp = 0

    def _init_dye_particles(self):
        rng = np.random.default_rng(99)
        pts = np.stack(
            [
                rng.uniform(-self.box_half[0] + 0.04, self.box_half[0] - 0.04, self.num_particles),
                rng.uniform(-self.box_half[1] + 0.04, self.box_half[1] - 0.04, self.num_particles),
                rng.uniform(-self.box_half[2] + 0.04, self.box_half[2] - 0.04, self.num_particles),
            ],
            axis=1,
        ).astype(np.float32)
        self.dye_pos = wp.array(pts, dtype=wp.vec3, device=self.device)
        self.dye_colors = wp.array(np.ones((self.num_particles, 3), dtype=np.float32), dtype=wp.vec3, device=self.device)
        self.dye_radii = wp.full(self.num_particles, 0.010, dtype=float, device=self.device)

    def step(self):
        self.frame += 1

        if self.spp < self.max_spp:
            walks = 4 if self.spp < 24 else 2
            wp.launch(
                wos_porous_3d_diffusion_kernel,
                dim=self.slice_w * self.slice_h,
                inputs=[
                    self.slice_pts,
                    self.beads_gpu,
                    wp.vec3(*self.box_half),
                    0.012,
                    walks,
                    96,
                    7001 + self.frame * 23,
                    self.accum_c_gpu,
                    self.accum_cnt_gpu,
                    self.pore_mask_gpu,
                ],
                device=self.device,
            )
            self.spp += walks

            c_acc = self.accum_c_gpu.numpy()
            cnt = np.maximum(self.accum_cnt_gpu.numpy(), 1)
            mask = self.pore_mask_gpu.numpy().reshape(self.slice_h, self.slice_w)
            self.conc_2d = np.clip((c_acc / cnt).reshape(self.slice_h, self.slice_w), 0.0, 1.0).astype(np.float32)

            rgb = colormap_dye_red_blue(self.conc_2d)
            if self.show_contours:
                contours = np.abs(np.sin(self.conc_2d * math.pi * 10.0))
                cmask = np.clip((0.06 - contours) / 0.06, 0.0, 1.0)
                rgb = np.clip(rgb + cmask[..., None] * np.array([0.28, 0.28, 0.34], dtype=np.float32), 0.0, 1.0)

            # Dark ceramic cross-section inside impermeable solid beads
            solid_col = np.array([0.08, 0.09, 0.12], dtype=np.float32)
            rgb = np.where(mask[..., None] > 0, rgb, solid_col)
            self.slice_tex = (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)

        if self.show_particles:
            wp.launch(
                step_brownian_dye_particles_kernel,
                dim=self.num_particles,
                inputs=[
                    self.dye_pos,
                    self.dye_colors,
                    self.beads_gpu,
                    wp.vec3(*self.box_half),
                    0.014,
                    9901 + self.frame * 11,
                ],
                device=self.device,
            )

    def render(self):
        t0 = time.perf_counter()
        self.viewer.begin_frame(self.frame / 60.0)

        if not self.static_logged:
            self.viewer.log_lines("/porous/chamber_frame", self.frame_starts, self.frame_ends, self.frame_colors)
            self.viewer.log_mesh(
                "/porous/red_reservoir",
                self.red_plate[0],
                self.red_plate[1],
                normals=self.red_plate[2],
                color=(0.95, 0.14, 0.20),
                backface_culling=False,
                roughness=0.25,
            )
            self.viewer.log_mesh(
                "/porous/blue_reservoir",
                self.blue_plate[0],
                self.blue_plate[1],
                normals=self.blue_plate[2],
                color=(0.06, 0.62, 0.98),
                backface_culling=False,
                roughness=0.25,
            )
            self.viewer.log_mesh(
                "/porous/unit_bead",
                self.unit_sphere_pts,
                self.unit_sphere_idx,
                normals=self.unit_sphere_nrm,
                hidden=True,
            )
            self.static_logged = True

        self.viewer.log_instances(
            "/porous/solid_beads",
            "/porous/unit_bead",
            self.bead_xforms,
            self.bead_scales,
            self.bead_colors,
            self.bead_mats,
            hidden=not self.show_beads,
        )

        log_textured_mesh(
            self.viewer,
            "/porous/dye_slice",
            self.slice_pts,
            self.slice_idx,
            normals=self.slice_nrm,
            uvs=self.slice_uvs,
            texture=self.slice_tex,
            backface_culling=False,
            color=(1.0, 1.0, 1.0),
            roughness=0.22,
            metallic=0.0,
        )

        self.viewer.log_points(
            "/porous/dye_particles",
            self.dye_pos,
            self.dye_radii,
            self.dye_colors,
            hidden=not self.show_particles,
        )

        self.viewer.end_frame()
        dt = time.perf_counter() - t0
        self.last_fps = 0.85 * self.last_fps + 0.15 * (1.0 / max(dt, 1e-6))

    def show_panel(self, ui):
        if ui.collapsing_header("3D Porous Medium Dye Diffusion (GPU WoS)", ui.TreeNodeFlags_.default_open.value):
            ui.text(f"Live FPS: {self.last_fps:.1f} | SPP: {self.spp} | Solid Beads: {len(self.beads_np)}")
            ui.text("Left: Crimson Red | Right: Electric Blue -> Violet Mix")

            limit = float(self.box_half[2] - 0.04) if self.slice_axis == 0 else float(self.box_half[1] - 0.04)
            label = "Horizontal Slice Z [m]" if self.slice_axis == 0 else "Vertical Slice Y [m]"
            changed_p, new_p = ui.slider_float(label, self.slice_pos, -limit, limit)
            if changed_p:
                self.slice_pos = new_p
                self._rebuild_slice_geometry()

            if ui.button("Switch Slice Orientation (XY <-> XZ)"):
                self.slice_axis = 1 - self.slice_axis
                self.slice_pos = 0.0
                self._rebuild_slice_geometry()

            if ui.button("Regenerate Random Porous Beads"):
                self.pore_seed += 17
                self._rebuild_beads(self.pore_seed)
                self._rebuild_slice_geometry()

            _, self.show_beads = ui.checkbox("Show 3D Solid Pore Beads", self.show_beads)
            _, self.show_particles = ui.checkbox("Show 3D Brownian Dye Molecules", self.show_particles)
            _, self.show_contours = ui.checkbox("Show Iso-Concentration Contours", self.show_contours)

    def test_final(self):
        assert np.isfinite(self.conc_2d).all(), "Non-finite porous dye concentration"
        assert self.conc_2d.min() < 0.15 and self.conc_2d.max() > 0.85, "Expected Red (0) and Blue (1) dye ends"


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
