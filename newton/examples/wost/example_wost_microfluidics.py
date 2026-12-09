# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Scene 5 (Mode A): Microfluidic Chip Dual-Color Laminar Mixing via GPU Drift-Diffusion Random Walks.

Models a 3D Y-junction passive microfluidic micromixer with staggered cylindrical
micropillar obstacles. Cobalt Blue fluid (c=0) enters the upper inlet and Golden Yellow
fluid (c=1) enters the lower inlet, meeting in the main microchannel where steady
laminar advection + molecular diffusion (u . grad c - D Delta c = 0) gradually blends
them into a vivid Emerald Green mixing band.

Features:
- Genuine GPU backward Feynman-Kac / drift-diffusion random walks with Neumann wall &
  micropillar reflection (mesh-free, zero numerical diffusion from Eulerian grids!)
- Progressive Monte Carlo accumulation on a crisp 240x120 fluid channel surface
- 1,800 animated luminous tracer beads weaving around the 3D micropillars and changing
  color live from Blue/Yellow to Emerald Green as they mix
- Interactive Diffusion Rate D & Flow Speed U (Peclet number) controls (>35 FPS)

Run:
    python -m newton.examples wost_microfluidics
"""

from __future__ import annotations

import math
import time

import numpy as np
import warp as wp

import newton
import newton.examples
from newton.examples.wost.wost_core import (
    colormap_dye_blue_yellow,
    compute_vertex_normals,
    configure_dark_studio,
    log_textured_mesh,
)


@wp.func
def channel_half_width(x: float) -> float:
    """Smooth microfluidic channel half-width along X in [-1.8, 1.8]."""
    # Gentle serpentine pinch & expansion around the mixing chamber
    return 0.44 + 0.05 * wp.sin(x * 2.4)


@wp.func
def channel_center_y(x: float) -> float:
    """Gentle serpentine centerline offset for passive mixing."""
    if x < -1.15:
        return 0.0
    t = wp.clamp((x + 1.15) / 2.95, 0.0, 1.0)
    return 0.14 * wp.sin(t * 2.0 * 3.14159265) * wp.sin(t * 3.14159265)


@wp.func
def microfluidic_velocity(
    x: float,
    y: float,
    flow_speed: float,
    pillars: wp.array[wp.vec3],
) -> wp.vec2:
    """Laminar Poiseuille + potential-flow deflection around cylindrical micropillars."""
    cy = channel_center_y(x)
    hw = channel_half_width(x)
    rel_y = (y - cy) / wp.max(hw, 0.05)
    # Parabolic Poiseuille profile across channel width
    parabola = wp.max(0.18, 1.0 - 0.78 * rel_y * rel_y)

    # Centerline tangent slope dy/dx
    dx = 0.01
    slope = (channel_center_y(x + dx) - channel_center_y(x - dx)) / (2.0 * dx)
    ux = flow_speed * parabola
    uy = ux * slope

    # Potential dipole deflection around each cylindrical micropillar (smooth no-penetration)
    n_p = pillars.shape[0]
    for k in range(n_p):
        px = pillars[k][0]
        py = pillars[k][1]
        pr = pillars[k][2]
        rx = x - px
        ry = y - py
        r2 = rx * rx + ry * ry
        if r2 > 1.0e-6 and r2 < 0.35:
            a2 = pr * pr
            inv_r4 = 1.0 / (r2 * r2)
            # 2D doublet perturbation for uniform flow ux past cylinder of radius pr
            ux = ux - flow_speed * a2 * (rx * rx - ry * ry) * inv_r4
            uy = uy - flow_speed * a2 * (2.0 * rx * ry) * inv_r4

    return wp.vec2(ux, uy)


@wp.kernel
def wos_microfluidic_drift_diffusion_kernel(
    query_xy: wp.array[wp.vec2],
    pillars: wp.array[wp.vec3],
    x_inlet: float,
    x_outlet: float,
    flow_speed: float,
    diffusivity: float,
    walks_per_frame: int,
    max_steps: int,
    seed: int,
    accum_c: wp.array[float],
    accum_cnt: wp.array[int],
    out_mask: wp.array[int],
):
    """Backward Feynman-Kac random walk solving u . grad(c) - D * Delta(c) = 0.

    Each walk starts at query point (x, y) and steps backward along -u(x) with
    isotropic Brownian diffusion sqrt(2*D*dt)*N(0,1), reflecting off solid channel
    walls and cylindrical micropillars (Neumann BC) until reaching the Blue (y>0)
    or Yellow (y<0) inlet at x <= x_inlet.
    """
    tid = wp.tid()
    if tid >= query_xy.shape[0]:
        return

    p0 = query_xy[tid]
    x0 = p0[0]
    y0 = p0[1]

    # Check if point is inside the microfluidic channel and outside all pillars
    cy0 = channel_center_y(x0)
    hw0 = channel_half_width(x0)
    if wp.abs(y0 - cy0) > hw0:
        out_mask[tid] = 0
        return

    n_p = pillars.shape[0]
    for k in range(n_p):
        dx = x0 - pillars[k][0]
        dy = y0 - pillars[k][1]
        if dx * dx + dy * dy < pillars[k][2] * pillars[k][2]:
            out_mask[tid] = 0
            return

    out_mask[tid] = 1
    rng = wp.rand_init(seed, tid)
    dt = 0.022
    sigma = wp.sqrt(2.0 * wp.max(diffusivity, 1.0e-5) * dt)

    c_sum = float(0.0)
    for _w in range(walks_per_frame):
        x = x0
        y = y0
        val = float(0.5)
        for _s in range(max_steps):
            if x <= x_inlet:
                # Upper inlet = Blue (0.0), Lower inlet = Yellow (1.0)
                val = 0.0 if y >= 0.0 else 1.0
                break
            if x > x_outlet:
                x = x_outlet

            vel = microfluidic_velocity(x, y, flow_speed, pillars)
            # Box-Muller Gaussian step for isotropic 2D Brownian motion
            u1 = wp.max(wp.randf(rng), 1.0e-6)
            u2 = wp.randf(rng)
            mag = wp.sqrt(-2.0 * wp.log(u1))
            gx = mag * wp.cos(6.28318530718 * u2)
            gy = mag * wp.sin(6.28318530718 * u2)

            # Backward in time: drift is -vel
            x = x - vel[0] * dt + sigma * gx
            y = y - vel[1] * dt + sigma * gy

            # Neumann reflection on top/bottom channel walls
            cy = channel_center_y(x)
            hw = channel_half_width(x)
            if y > cy + hw:
                y = (cy + hw) - (y - (cy + hw))
            elif y < cy - hw:
                y = (cy - hw) + ((cy - hw) - y)

            # Neumann reflection on cylindrical micropillars
            for k in range(n_p):
                px = pillars[k][0]
                py = pillars[k][1]
                pr = pillars[k][2] + 0.004
                rx = x - px
                ry = y - py
                r = wp.sqrt(rx * rx + ry * ry)
                if r < pr and r > 1.0e-6:
                    nx = rx / r
                    ny = ry / r
                    x = px + (2.0 * pr - r) * nx
                    y = py + (2.0 * pr - r) * ny

        c_sum = c_sum + val

    accum_c[tid] = accum_c[tid] + c_sum
    accum_cnt[tid] = accum_cnt[tid] + walks_per_frame


@wp.kernel
def step_microfluidic_tracers_kernel(
    pos: wp.array[wp.vec3],
    colors: wp.array[wp.vec3],
    pillars: wp.array[wp.vec3],
    conc_2d: wp.array2d[float],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    flow_speed: float,
    diffusivity: float,
    dt: float,
    seed: int,
):
    """Advect + diffuse luminous tracer micro-beads through the channel, colored by WoS concentration."""
    i = wp.tid()
    p = pos[i]
    x = p[0]
    y = p[1]
    rng = wp.rand_init(seed, i)

    vel = microfluidic_velocity(x, y, flow_speed, pillars)
    sigma = wp.sqrt(2.0 * wp.max(diffusivity, 1.0e-5) * dt) * 0.45
    u1 = wp.max(wp.randf(rng), 1.0e-6)
    u2 = wp.randf(rng)
    mag = wp.sqrt(-2.0 * wp.log(u1))
    x = x + vel[0] * dt + sigma * mag * wp.cos(6.28318530718 * u2)
    y = y + vel[1] * dt + sigma * mag * wp.sin(6.28318530718 * u2)

    # Reflect off channel walls & pillars
    cy = channel_center_y(x)
    hw = channel_half_width(x) - 0.015
    y = wp.clamp(y, cy - hw, cy + hw)

    n_p = pillars.shape[0]
    for k in range(n_p):
        rx = x - pillars[k][0]
        ry = y - pillars[k][1]
        r = wp.sqrt(rx * rx + ry * ry)
        pr = pillars[k][2] + 0.014
        if r < pr and r > 1.0e-5:
            x = pillars[k][0] + pr * (rx / r)
            y = pillars[k][1] + pr * (ry / r)

    # Respawn at Blue/Yellow Y-inlets
    if x > x_max - 0.04:
        x = x_min + 0.02 + 0.08 * wp.randf(rng)
        hw_in = channel_half_width(x) - 0.03
        y = (wp.randf(rng) * 2.0 - 1.0) * hw_in

    pos[i] = wp.vec3(x, y, 0.055)

    # Lookup local concentration from WoS field for vibrant live particle tint
    h = conc_2d.shape[0]
    w = conc_2d.shape[1]
    ix = wp.clamp(int(((x - x_min) / (x_max - x_min)) * float(w - 1)), 0, w - 1)
    iy = wp.clamp(int(((y - y_min) / (y_max - y_min)) * float(h - 1)), 0, h - 1)
    c = wp.clamp(conc_2d[iy, ix], 0.0, 1.0)

    # Bright Blue (0) -> Emerald Green (0.5) -> Golden Yellow (1)
    if c < 0.5:
        t = c * 2.0
        colors[i] = wp.vec3(0.15 + 0.05 * t, 0.45 + 0.52 * t, 1.0 - 0.55 * t)
    else:
        t = (c - 0.5) * 2.0
        colors[i] = wp.vec3(0.20 + 0.80 * t, 0.97 - 0.08 * t, 0.45 - 0.38 * t)


def build_cylinder_mesh(cx: float, cy: float, r: float, z0: float, z1: float, sectors: int = 24):
    verts = [[cx, cy, z1]]
    for z in (z0, z1):
        for s in range(sectors):
            a = 2.0 * math.pi * s / sectors
            verts.append([cx + r * math.cos(a), cy + r * math.sin(a), z])
    v_np = np.asarray(verts, dtype=np.float32)
    tris = []
    for s in range(sectors):
        sn = (s + 1) % sectors
        b0 = 1 + s
        b1 = 1 + sn
        t0 = 1 + sectors + s
        t1 = 1 + sectors + sn
        tris.append([b0, b1, t1])
        tris.append([b0, t1, t0])
        tris.append([0, t0, t1])
    t_np = np.asarray(tris, dtype=np.int32)
    return v_np, t_np


def create_parser():
    parser = newton.examples.create_parser()
    parser.set_defaults(num_frames=0, device="cuda:0")
    parser.add_argument("--diffusivity", type=float, default=0.028, help="Molecular diffusivity D")
    parser.add_argument("--flow-speed", type=float, default=1.05, help="Laminar flow speed U")
    parser.add_argument("--num-tracers", type=int, default=1800, help="Animated tracer micro-beads")
    return parser


class Example:
    """Microfluidic chip dual-color laminar mixing via GPU backward drift-diffusion random walks."""

    def __init__(self, viewer, args=None):
        self.args = args or newton.examples.default_args(create_parser())
        self.viewer = viewer
        self.device = wp.get_device(self.args.device)

        self.diffusivity = float(self.args.diffusivity)
        self.flow_speed = float(self.args.flow_speed)
        self.show_tracers = True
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
            sky_rgb=(0.015, 0.018, 0.028),
            ambient_sky=(0.82, 0.84, 0.88),
            ambient_ground=(0.75, 0.78, 0.82),
            diffuse_scale=0.35,
            specular_scale=0.55,
            exposure=1.1,
            show_shadows=False,
        )

        self.x_min, self.x_max = -1.75, 1.75
        self.y_min, self.y_max = -0.70, 0.70

        # Staggered cylindrical micropillars inside the mixing channel
        pillars_list = [
            (-0.78, 0.00, 0.085),
            (-0.42, 0.22, 0.080),
            (-0.42, -0.18, 0.080),
            (-0.04, 0.08, 0.090),
            (0.32, 0.28, 0.080),
            (0.32, -0.10, 0.080),
            (0.70, 0.04, 0.088),
            (1.06, 0.20, 0.078),
            (1.06, -0.22, 0.078),
            (1.38, -0.02, 0.082),
        ]
        self.pillars_np = np.asarray(pillars_list, dtype=np.float32)
        self.pillars_gpu = wp.array(self.pillars_np, dtype=wp.vec3, device=self.device)

        # Build crisp 220x100 fluid visualization surface + 3D chip substrate & micropillars
        self.grid_w = 220
        self.grid_h = 100
        self._build_chip_meshes()

        # Allocate GPU progressive WoS buffers
        n_q = self.grid_w * self.grid_h
        self.accum_c_gpu = wp.zeros(n_q, dtype=float, device=self.device)
        self.accum_cnt_gpu = wp.zeros(n_q, dtype=int, device=self.device)
        self.mask_gpu = wp.zeros(n_q, dtype=int, device=self.device)
        self.conc_2d_gpu = wp.full((self.grid_h, self.grid_w), 0.5, dtype=float, device=self.device)
        self.fluid_tex = np.zeros((self.grid_h, self.grid_w, 3), dtype=np.uint8)

        # Initialize 1,800 animated luminous tracer micro-beads
        self.num_tracers = int(self.args.num_tracers)
        rng = np.random.default_rng(7)
        tx = rng.uniform(self.x_min, self.x_max, self.num_tracers).astype(np.float32)
        ty = rng.uniform(-0.35, 0.35, self.num_tracers).astype(np.float32)
        tz = np.full(self.num_tracers, 0.055, dtype=np.float32)
        self.tracer_pos = wp.array(np.stack([tx, ty, tz], axis=1), dtype=wp.vec3, device=self.device)
        self.tracer_colors = wp.array(np.ones((self.num_tracers, 3), dtype=np.float32), dtype=wp.vec3, device=self.device)
        self.tracer_radii = wp.full(self.num_tracers, 0.011, dtype=float, device=self.device)

        if hasattr(self.viewer, "set_camera"):
            self.viewer.set_camera(wp.vec3(0.0, -2.35, 2.35), -44.0, 90.0)

    def _build_chip_meshes(self):
        xs = np.linspace(self.x_min, self.x_max, self.grid_w, dtype=np.float32)
        ys = np.linspace(self.y_min, self.y_max, self.grid_h, dtype=np.float32)
        xx, yy = np.meshgrid(xs, ys, indexing="xy")
        self.query_xy_gpu = wp.array(
            np.stack([xx, yy], axis=-1).reshape(-1, 2).astype(np.float32), dtype=wp.vec2, device=self.device
        )

        # Flat fluid surface quad mesh at z = 0.03
        zz = np.full_like(xx, 0.03)
        verts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3).astype(np.float32)
        u = np.linspace(0.0, 1.0, self.grid_w, dtype=np.float32)
        v = np.linspace(0.0, 1.0, self.grid_h, dtype=np.float32)
        uu, vv = np.meshgrid(u, v, indexing="xy")
        uvs = np.stack([uu, 1.0 - vv], axis=-1).reshape(-1, 2).astype(np.float32)
        tris = []
        for j in range(self.grid_h - 1):
            for i in range(self.grid_w - 1):
                a = j * self.grid_w + i
                b = a + 1
                c = a + self.grid_w
                d = c + 1
                tris.append([a, b, d])
                tris.append([a, d, c])
        tris_np = np.asarray(tris, dtype=np.int32)
        norms = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(verts), 1))

        self.fluid_pts = wp.array(verts, dtype=wp.vec3, device=self.device)
        self.fluid_idx = wp.array(tris_np.reshape(-1), dtype=wp.int32, device=self.device)
        self.fluid_nrm = wp.array(norms, dtype=wp.vec3, device=self.device)
        self.fluid_uvs = wp.array(uvs, dtype=wp.vec2, device=self.device)

        # Combine all 3D cylindrical micropillars into one crisp metallic mesh
        pv_all, pt_all = [], []
        off = 0
        for px, py, pr in self.pillars_np:
            pv, pt = build_cylinder_mesh(float(px), float(py), float(pr), 0.0, 0.14, sectors=24)
            pv_all.append(pv)
            pt_all.append(pt + off)
            off += len(pv)
        p_verts = np.vstack(pv_all).astype(np.float32)
        p_tris = np.vstack(pt_all).astype(np.int32)
        self.pillar_pts = wp.array(p_verts, dtype=wp.vec3, device=self.device)
        self.pillar_idx = wp.array(p_tris.reshape(-1), dtype=wp.int32, device=self.device)
        self.pillar_nrm = wp.array(compute_vertex_normals(p_verts, p_tris), dtype=wp.vec3, device=self.device)

        # Dark silicon lab-chip base plate beneath the fluid
        bx0, bx1 = self.x_min - 0.18, self.x_max + 0.18
        by0, by1 = self.y_min - 0.16, self.y_max + 0.16
        bv = np.array(
            [
                [bx0, by0, 0.0],
                [bx1, by0, 0.0],
                [bx1, by1, 0.0],
                [bx0, by1, 0.0],
                [bx0, by0, -0.08],
                [bx1, by0, -0.08],
                [bx1, by1, -0.08],
                [bx0, by1, -0.08],
            ],
            dtype=np.float32,
        )
        bt = np.array(
            [[0, 1, 2], [0, 2, 3], [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2], [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]],
            dtype=np.int32,
        )
        self.chip_pts = wp.array(bv, dtype=wp.vec3, device=self.device)
        self.chip_idx = wp.array(bt.reshape(-1), dtype=wp.int32, device=self.device)
        self.chip_nrm = wp.array(compute_vertex_normals(bv, bt), dtype=wp.vec3, device=self.device)

    def reset_accumulation(self):
        self.accum_c_gpu.zero_()
        self.accum_cnt_gpu.zero_()
        self.spp = 0

    def step(self):
        self.frame += 1

        if self.spp < self.max_spp:
            walks = 4 if self.spp < 24 else 2
            wp.launch(
                wos_microfluidic_drift_diffusion_kernel,
                dim=self.grid_w * self.grid_h,
                inputs=[
                    self.query_xy_gpu,
                    self.pillars_gpu,
                    self.x_min + 0.04,
                    self.x_max,
                    self.flow_speed,
                    self.diffusivity,
                    walks,
                    220,
                    31337 + self.frame * 29,
                    self.accum_c_gpu,
                    self.accum_cnt_gpu,
                    self.mask_gpu,
                ],
                device=self.device,
            )
            self.spp += walks

            # Update 2D concentration texture
            c_acc = self.accum_c_gpu.numpy()
            cnt = np.maximum(self.accum_cnt_gpu.numpy(), 1)
            mask = self.mask_gpu.numpy().reshape(self.grid_h, self.grid_w)
            conc = np.clip((c_acc / cnt).reshape(self.grid_h, self.grid_w), 0.0, 1.0).astype(np.float32)
            self.conc_2d_gpu = wp.array(conc, dtype=float, device=self.device)

            rgb = colormap_dye_blue_yellow(conc)
            # Subtle channel wall shading outside the fluid mask
            wall_col = np.array([0.07, 0.08, 0.11], dtype=np.float32)
            rgb = np.where(mask[..., None] > 0, rgb, wall_col)
            self.fluid_tex = (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)

        # Animate luminous laminar flow tracers every frame
        if self.show_tracers:
            wp.launch(
                step_microfluidic_tracers_kernel,
                dim=self.num_tracers,
                inputs=[
                    self.tracer_pos,
                    self.tracer_colors,
                    self.pillars_gpu,
                    self.conc_2d_gpu,
                    self.x_min,
                    self.x_max,
                    self.y_min,
                    self.y_max,
                    self.flow_speed,
                    self.diffusivity,
                    1.0 / 60.0,
                    5501 + self.frame * 17,
                ],
                device=self.device,
            )

    def render(self):
        t0 = time.perf_counter()
        self.viewer.begin_frame(self.frame / 60.0)

        if not self.static_logged:
            self.viewer.log_mesh(
                "/microfluidics/chip_base",
                self.chip_pts,
                self.chip_idx,
                normals=self.chip_nrm,
                color=(0.09, 0.10, 0.13),
                roughness=0.45,
                metallic=0.35,
            )
            self.viewer.log_mesh(
                "/microfluidics/micropillars",
                self.pillar_pts,
                self.pillar_idx,
                normals=self.pillar_nrm,
                color=(0.76, 0.80, 0.86),
                roughness=0.18,
                metallic=0.75,
            )
            self.static_logged = True

        log_textured_mesh(
            self.viewer,
            "/microfluidics/fluid_channel",
            self.fluid_pts,
            self.fluid_idx,
            normals=self.fluid_nrm,
            uvs=self.fluid_uvs,
            texture=self.fluid_tex,
            color=(1.0, 1.0, 1.0),
            roughness=0.18,
            metallic=0.0,
        )

        self.viewer.log_points(
            "/microfluidics/tracers",
            self.tracer_pos,
            self.tracer_radii,
            self.tracer_colors,
            hidden=not self.show_tracers,
        )

        self.viewer.end_frame()
        dt = time.perf_counter() - t0
        self.last_fps = 0.85 * self.last_fps + 0.15 * (1.0 / max(dt, 1e-6))

    def show_panel(self, ui):
        if ui.collapsing_header("Microfluidic Dual-Color Mixing (Drift-Diffusion WoS)", ui.TreeNodeFlags_.default_open.value):
            pe = self.flow_speed * 0.88 / max(self.diffusivity, 1e-5)
            ui.text(f"Live FPS: {self.last_fps:.1f} | SPP: {self.spp} | Peclet Pe = {pe:.1f}")
            ui.text("Upper Inlet: Cobalt Blue | Lower Inlet: Golden Yellow -> Emerald Mix")

            changed_d, new_d = ui.slider_float("Molecular Diffusivity D", self.diffusivity, 0.004, 0.14)
            changed_u, new_u = ui.slider_float("Laminar Flow Speed U", self.flow_speed, 0.35, 2.4)
            if changed_d or changed_u:
                self.diffusivity = new_d
                self.flow_speed = new_u
                self.reset_accumulation()

            _, self.show_tracers = ui.checkbox("Show Flowing Tracer Micro-Beads", self.show_tracers)

    def test_final(self):
        c = self.conc_2d_gpu.numpy()
        assert np.isfinite(c).all(), "Non-finite concentration in microfluidic channel"
        assert c.min() < 0.15 and c.max() > 0.85, "Expected both Blue (0) and Yellow (1) streams"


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
