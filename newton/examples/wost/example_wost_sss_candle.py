# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Scene 4: Wax Candle Volumetric Subsurface Scattering via GPU Screened-Poisson WoS.

Models a sculpted melting wax pillar candle with a concave top wax pool, cotton wick,
brass dish, and animated multi-layered flickering candle flame.

The flame acts as an intense warm point light source illuminating the top wax cup and
wick cavity. GPU 3-channel RGB Screened-Poisson Walk-on-Spheres solves the volumetric
photon diffusion equation (-Delta + sigma_tr_c^2) Phi_c = 0 inside the wax body:
- The thin upper wax rim & melted cup glow bright translucent honey-ivory
- Moving down the pillar, light smoothly attenuates with realistic red-shift
  (warm amber -> deep orange-red -> soft dark wax at the base)

Run:
    python -m newton.examples wost_sss_candle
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
    ManifoldDenoiserGPU,
    compute_face_normals_and_centers,
    compute_vertex_normals,
    configure_dark_studio,
    log_textured_mesh,
    wos_sss_interior_rgb_kernel,
)


def build_sculpted_candle_mesh(
    radius: float = 0.16,
    height: float = 0.62,
    sectors: int = 64,
    z_rings: int = 56,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a watertight sculpted melting wax candle with a concave top pool & organic drips."""
    # Profile from bottom center -> outer base -> wavy cylinder wall -> organic rim -> concave top pool -> center
    verts = []
    # 0: bottom center
    verts.append([0.0, 0.0, 0.0])

    ring_offsets = []
    # Outer wall rings from z=0 to z=height
    for iz in range(z_rings):
        tz = iz / float(z_rings - 1)
        ring_offsets.append(len(verts))
        for s in range(sectors):
            ang = 2.0 * math.pi * s / sectors
            # Subtle organic melted wax drips near the upper half
            drip_wave = (
                0.008 * math.sin(3.0 * ang + 0.5) * math.exp(-((tz - 0.85) ** 2) / 0.03)
                + 0.006 * math.sin(5.0 * ang - 1.1) * math.exp(-((tz - 0.78) ** 2) / 0.04)
                + 0.004 * math.cos(7.0 * ang + 0.2) * (tz**3)
            )
            # Soft rounded bevel at bottom and top rim
            r_local = radius + drip_wave
            if tz > 0.94:
                bevel = (tz - 0.94) / 0.06
                r_local -= 0.012 * (1.0 - math.sqrt(max(0.0, 1.0 - bevel * bevel)))
            # Organic uneven melted rim height
            rim_mod = 0.022 * math.sin(2.0 * ang + 0.3) + 0.012 * math.cos(3.0 * ang - 0.8)
            z_local = tz * (height + rim_mod)
            verts.append([r_local * math.cos(ang), r_local * math.sin(ang), z_local])

    # Concave melted wax cup sloping down from the rim to the wick base
    cup_rings = 10
    for ic in range(1, cup_rings):
        tc = ic / float(cup_rings)  # 0 at rim, 1 at center
        r_cup = (radius - 0.012) * (1.0 - tc)
        ring_offsets.append(len(verts))
        for s in range(sectors):
            ang = 2.0 * math.pi * s / sectors
            rim_mod = (1.0 - tc) * (0.022 * math.sin(2.0 * ang + 0.3) + 0.012 * math.cos(3.0 * ang - 0.8))
            # Concave depression: 7.5 cm deep melted pool around the wick!
            cup_dip = 0.075 * math.sin(tc * math.pi * 0.5) ** 1.3
            z_cup = height + rim_mod - cup_dip
            verts.append([r_cup * math.cos(ang), r_cup * math.sin(ang), z_cup])

    # Top pool center vertex
    top_center_idx = len(verts)
    verts.append([0.0, 0.0, height - 0.078])

    verts_np = np.asarray(verts, dtype=np.float32)
    tris = []

    # Bottom cap
    r0 = ring_offsets[0]
    for s in range(sectors):
        sn = (s + 1) % sectors
        tris.append([0, r0 + sn, r0 + s])

    # Side wall + cup rings
    for ir in range(len(ring_offsets) - 1):
        a0 = ring_offsets[ir]
        b0 = ring_offsets[ir + 1]
        for s in range(sectors):
            sn = (s + 1) % sectors
            tris.append([a0 + s, a0 + sn, b0 + sn])
            tris.append([a0 + s, b0 + sn, b0 + s])

    # Top pool center fan
    rlast = ring_offsets[-1]
    for s in range(sectors):
        sn = (s + 1) % sectors
        tris.append([rlast + s, rlast + sn, top_center_idx])

    tris_np = np.asarray(tris, dtype=np.int32)
    normals = compute_vertex_normals(verts_np, tris_np)
    return verts_np, tris_np, normals


def build_teardrop_flame(base_z: float, radius: float, height: float, sway_x: float = 0.0, sway_y: float = 0.0):
    """Build a smooth teardrop candle flame mesh with organic sway."""
    rings = 18
    sectors = 20
    verts = []
    for i in range(rings):
        t = i / float(rings - 1)
        # Teardrop radius profile: plump bottom, tapered tip
        r = radius * math.sin(t * math.pi) * ((1.0 - t) ** 0.45) * 1.45
        z = base_z + t * height
        sx = sway_x * (t * t)
        sy = sway_y * (t * t)
        for s in range(sectors):
            ang = 2.0 * math.pi * s / sectors
            verts.append([sx + r * math.cos(ang), sy + r * math.sin(ang), z])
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
    tris_np = np.asarray(tris, dtype=np.int32)
    return verts_np, tris_np, compute_vertex_normals(verts_np, tris_np)


@wp.kernel
def eval_candle_flame_irradiance_kernel(
    face_centers: wp.array[wp.vec3],
    face_normals: wp.array[wp.vec3],
    mesh_id: wp.uint64,
    flame_pos: wp.vec3,
    flame_color: wp.vec3,
    flame_power: float,
    eps: float,
    out_incident_rgb: wp.array[wp.vec3],
):
    """Evaluate intense top-pool & rim irradiance from the candle flame with shadow rays."""
    fid = wp.tid()
    if fid >= face_centers.shape[0]:
        return

    p = face_centers[fid]
    n = face_normals[fid]
    to_flame = flame_pos - p
    dist = wp.length(to_flame)
    wi = to_flame / wp.max(dist, 1.0e-5)

    ndotl = wp.dot(n, wi)
    irr = wp.vec3(0.008, 0.006, 0.005)  # Tiny dark-room ambient

    if ndotl > 0.0:
        hit = wp.mesh_query_ray(mesh_id, p + (1.5 * eps) * n, wi, wp.max(dist - 2.0 * eps, 0.0))
        if not hit.result:
            # Soft inverse-square falloff from the flame sitting right above the wax cup
            atten = flame_power * ndotl / (0.012 + dist * dist)
            irr = irr + flame_color * atten

    out_incident_rgb[fid] = irr


@wp.kernel
def composite_candle_tonemap_kernel(
    accum_rgb: wp.array[wp.vec3],
    accum_count: wp.array[int],
    direct_rgb: wp.array[wp.vec3],
    wax_albedo: wp.vec3,
    flicker_gain: float,
    exposure: float,
    out_rgb: wp.array[wp.vec3],
):
    """Composite volumetric WoS wax diffusion + direct cup glow with warm filmic tone mapping."""
    fid = wp.tid()
    if fid >= accum_rgb.shape[0]:
        return

    cnt = wp.max(accum_count[fid], 1)
    sss = accum_rgb[fid] / float(cnt)
    dir_c = direct_rgb[fid]

    lin = wp.vec3(
        (sss[0] * 1.9 + dir_c[0] * 0.25) * wax_albedo[0],
        (sss[1] * 1.9 + dir_c[1] * 0.25) * wax_albedo[1],
        (sss[2] * 1.9 + dir_c[2] * 0.25) * wax_albedo[2],
    ) * (exposure * flicker_gain)

    r = (lin[0] * (2.51 * lin[0] + 0.03)) / (lin[0] * (2.43 * lin[0] + 0.59) + 0.14)
    g = (lin[1] * (2.51 * lin[1] + 0.03)) / (lin[1] * (2.43 * lin[1] + 0.59) + 0.14)
    b = (lin[2] * (2.51 * lin[2] + 0.03)) / (lin[2] * (2.43 * lin[2] + 0.59) + 0.14)

    out_rgb[fid] = wp.vec3(
        wp.pow(wp.clamp(r, 0.0, 1.0), 0.76),
        wp.pow(wp.clamp(g, 0.0, 1.0), 0.76),
        wp.pow(wp.clamp(b, 0.0, 1.0), 0.76),
    )


WAX_PRESETS = {
    "Warm Honey Wax": {"sigma_tr": (2.2, 5.2, 11.5), "albedo": (1.00, 0.78, 0.42)},
    "Ivory Paraffin": {"sigma_tr": (2.4, 5.0, 10.2), "albedo": (1.00, 0.90, 0.74)},
    "Crimson Wax": {"sigma_tr": (1.8, 8.5, 12.0), "albedo": (0.98, 0.26, 0.18)},
    "Jade Wax": {"sigma_tr": (7.0, 2.2, 6.0), "albedo": (0.50, 0.98, 0.66)},
}


def create_parser():
    parser = newton.examples.create_parser()
    parser.set_defaults(num_frames=0, device="cuda:0")
    parser.add_argument("--walks-per-frame", type=int, default=4, help="Progressive WoS walks per face per frame")
    parser.add_argument("--max-spp", type=int, default=160, help="Target progressive samples per face")
    return parser


class Example:
    """Volumetric wax candle subsurface scattering solved via GPU RGB Screened-Poisson WoS."""

    def __init__(self, viewer, args=None):
        self.args = args or newton.examples.default_args(create_parser())
        self.viewer = viewer
        self.device = wp.get_device(self.args.device)

        self.preset_names = list(WAX_PRESETS.keys())
        self.preset_idx = 0
        self.sigma_scale = 1.0
        self.flame_power = 1.65
        self.exposure = 1.25
        self.enable_flicker = True
        self.frame = 0
        self.spp = 0
        self.last_fps = 60.0
        self.static_logged = False

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        self.model = builder.finalize(device=self.device)
        self.viewer.set_model(self.model)

        configure_dark_studio(
            self.viewer,
            sky_rgb=(0.004, 0.004, 0.007),
            ambient_sky=(1.0, 1.0, 1.0),
            ambient_ground=(1.0, 1.0, 1.0),
            diffuse_scale=0.04,
            specular_scale=0.18,
            exposure=1.15,
            show_shadows=False,
        )

        # 1. Sculpted candle body
        self.candle_height = 0.62
        verts, tris, normals = build_sculpted_candle_mesh(radius=0.16, height=self.candle_height, sectors=64, z_rings=56)
        self.verts_np = verts
        self.tris_np = tris
        self.face_normals_np, self.face_centers_np = compute_face_normals_and_centers(verts, tris)
        self.bbox_diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
        self.eps = 0.004 * self.bbox_diag
        self.flame_pos = np.array([0.0, 0.0, self.candle_height + 0.055], dtype=np.float32)

        self.bvh_points = wp.array(verts, dtype=wp.vec3, device=self.device)
        self.bvh_indices = wp.array(tris.reshape(-1), dtype=wp.int32, device=self.device)
        self.candle_mesh = wp.Mesh(points=self.bvh_points, indices=self.bvh_indices)

        self.face_centers_gpu = wp.array(self.face_centers_np, dtype=wp.vec3, device=self.device)
        self.face_normals_gpu = wp.array(self.face_normals_np, dtype=wp.vec3, device=self.device)
        self.incident_rgb_gpu = wp.zeros(len(tris), dtype=wp.vec3, device=self.device)
        self.accum_rgb_gpu = wp.zeros(len(tris), dtype=wp.vec3, device=self.device)
        self.accum_count_gpu = wp.zeros(len(tris), dtype=int, device=self.device)
        self.final_rgb_gpu = wp.zeros(len(tris), dtype=wp.vec3, device=self.device)
        self.atlas = FaceColorAtlas(verts, tris, normals, device=str(self.device))
        self.denoiser = ManifoldDenoiserGPU(tris, len(verts), device=str(self.device))

        # 2. Brass candle holder + charred wick
        self._build_holder_and_wick()
        self.reset_accumulation()

        if hasattr(self.viewer, "set_camera"):
            self.viewer.set_camera(wp.vec3(0.0, -1.25, 0.56), -14.0, 90.0)

    def _build_holder_and_wick(self):
        # Brass saucer dish
        profile = [(0.01, -0.04), (0.24, -0.04), (0.29, 0.01), (0.27, 0.025), (0.21, 0.002), (0.01, 0.0)]
        sectors = 40
        verts = []
        for r, z in profile:
            for s in range(sectors):
                a = 2.0 * math.pi * s / sectors
                verts.append([r * math.cos(a), r * math.sin(a), z])
        v_np = np.asarray(verts, dtype=np.float32)
        tris = []
        for i in range(len(profile) - 1):
            for s in range(sectors):
                sn = (s + 1) % sectors
                a = i * sectors + s
                b = i * sectors + sn
                c = (i + 1) * sectors + s
                d = (i + 1) * sectors + sn
                tris.append([a, b, d])
                tris.append([a, d, c])
        t_np = np.asarray(tris, dtype=np.int32)
        self.dish_pts = wp.array(v_np, dtype=wp.vec3, device=self.device)
        self.dish_idx = wp.array(t_np.reshape(-1), dtype=wp.int32, device=self.device)
        self.dish_nrm = wp.array(compute_vertex_normals(v_np, t_np), dtype=wp.vec3, device=self.device)

        # Cotton wick rising from the melted cup center
        w_base = self.candle_height - 0.078
        w_prof = [(0.006, w_base), (0.005, w_base + 0.055), (0.0035, w_base + 0.095)]
        wv = []
        for r, z in w_prof:
            for s in range(12):
                a = 2.0 * math.pi * s / 12
                wv.append([r * math.cos(a), r * math.sin(a), z])
        wv_np = np.asarray(wv, dtype=np.float32)
        wt = []
        for i in range(len(w_prof) - 1):
            for s in range(12):
                sn = (s + 1) % 12
                a = i * 12 + s
                b = i * 12 + sn
                c = (i + 1) * 12 + s
                d = (i + 1) * 12 + sn
                wt.append([a, b, d])
                wt.append([a, d, c])
        wt_np = np.asarray(wt, dtype=np.int32)
        self.wick_pts = wp.array(wv_np, dtype=wp.vec3, device=self.device)
        self.wick_idx = wp.array(wt_np.reshape(-1), dtype=wp.int32, device=self.device)
        self.wick_nrm = wp.array(compute_vertex_normals(wv_np, wt_np), dtype=wp.vec3, device=self.device)

    def reset_accumulation(self):
        self.accum_rgb_gpu.zero_()
        self.accum_count_gpu.zero_()
        self.spp = 0
        wp.launch(
            eval_candle_flame_irradiance_kernel,
            dim=len(self.tris_np),
            inputs=[
                self.face_centers_gpu,
                self.face_normals_gpu,
                self.candle_mesh.id,
                wp.vec3(*self.flame_pos),
                wp.vec3(1.00, 0.76, 0.38),  # Warm incandescent 1900K candle flame spectrum
                self.flame_power,
                self.eps,
                self.incident_rgb_gpu,
            ],
            device=self.device,
        )

    def step(self):
        self.frame += 1
        preset = WAX_PRESETS[self.preset_names[self.preset_idx]]

        if self.spp < int(self.args.max_spp):
            s = preset["sigma_tr"]
            sigma_vec = wp.vec3(s[0] * self.sigma_scale, s[1] * self.sigma_scale, s[2] * self.sigma_scale)
            wp.launch(
                wos_sss_interior_rgb_kernel,
                dim=len(self.tris_np),
                inputs=[
                    self.face_centers_gpu,
                    self.face_normals_gpu,
                    self.candle_mesh.id,
                    self.incident_rgb_gpu,
                    sigma_vec,
                    0.30,  # Wax-air Fresnel internal reflection (Robin BC)
                    self.eps,
                    self.bbox_diag,
                    int(self.args.walks_per_frame),
                    24,
                    8191 + self.frame * 19,
                    self.accum_rgb_gpu,
                    self.accum_count_gpu,
                ],
                device=self.device,
            )
            self.spp += int(self.args.walks_per_frame)

        # Gentle organic flame flicker
        t = self.frame * 0.08
        flicker = 1.0 + (0.045 * math.sin(t * 2.7) + 0.028 * math.sin(t * 6.3)) if self.enable_flicker else 1.0

        wp.launch(
            composite_candle_tonemap_kernel,
            dim=len(self.tris_np),
            inputs=[
                self.accum_rgb_gpu,
                self.accum_count_gpu,
                self.incident_rgb_gpu,
                wp.vec3(*preset["albedo"]),
                flicker,
                self.exposure,
                self.final_rgb_gpu,
            ],
            device=self.device,
        )

    def render(self):
        t0 = time.perf_counter()
        self.viewer.begin_frame(self.frame / 60.0)

        if not self.static_logged:
            self.viewer.log_mesh(
                "/candle/brass_dish",
                self.dish_pts,
                self.dish_idx,
                normals=self.dish_nrm,
                color=(0.45, 0.34, 0.16),
                roughness=0.30,
                metallic=0.85,
            )
            self.viewer.log_mesh(
                "/candle/wick",
                self.wick_pts,
                self.wick_idx,
                normals=self.wick_nrm,
                color=(0.08, 0.06, 0.05),
                roughness=0.95,
                metallic=0.0,
            )
            self.static_logged = True

        # Update wax candle volumetric SSS texture (GPU manifold-denoised < 0.2 ms!)
        smooth_gpu = self.denoiser.denoise(self.final_rgb_gpu, iterations=6)
        tex = self.atlas.pack_rgb(smooth_gpu.numpy())
        log_textured_mesh(
            self.viewer,
            "/candle/wax_body",
            self.atlas.points_gpu,
            self.atlas.indices_gpu,
            normals=self.atlas.normals_gpu,
            uvs=self.atlas.uvs_gpu,
            texture=tex,
            color=(1.0, 1.0, 1.0),
            roughness=0.38,
            metallic=0.0,
        )

        # Animated flickering inner + outer teardrop flame
        t = self.frame * 0.09
        sway_x = 0.012 * math.sin(t * 1.9) + 0.005 * math.sin(t * 4.7) if self.enable_flicker else 0.0
        sway_y = 0.009 * math.cos(t * 2.3) if self.enable_flicker else 0.0
        f_base = self.candle_height - 0.002

        ov, ot, on = build_teardrop_flame(f_base, radius=0.032, height=0.145, sway_x=sway_x, sway_y=sway_y)
        self.viewer.log_mesh(
            "/candle/flame_outer",
            wp.array(ov, dtype=wp.vec3, device=self.device),
            wp.array(ot.reshape(-1), dtype=wp.int32, device=self.device),
            normals=wp.array(on, dtype=wp.vec3, device=self.device),
            color=(1.0, 0.68, 0.16),
            roughness=0.05,
            metallic=0.0,
        )
        iv, it, inn = build_teardrop_flame(f_base + 0.008, radius=0.017, height=0.082, sway_x=sway_x * 0.6, sway_y=sway_y * 0.6)
        self.viewer.log_mesh(
            "/candle/flame_core",
            wp.array(iv, dtype=wp.vec3, device=self.device),
            wp.array(it.reshape(-1), dtype=wp.int32, device=self.device),
            normals=wp.array(inn, dtype=wp.vec3, device=self.device),
            color=(1.0, 0.98, 0.85),
            roughness=0.02,
            metallic=0.0,
        )

        self.viewer.end_frame()
        dt = time.perf_counter() - t0
        self.last_fps = 0.85 * self.last_fps + 0.15 * (1.0 / max(dt, 1e-6))

    def show_panel(self, ui):
        if ui.collapsing_header("Wax Candle Volumetric SSS (GPU WoS)", ui.TreeNodeFlags_.default_open.value):
            ui.text(f"Live FPS: {self.last_fps:.1f} | Faces: {len(self.tris_np):,} | SPP: {self.spp}")
            for idx, name in enumerate(self.preset_names):
                if ui.button(name):
                    self.preset_idx = idx
                    self.reset_accumulation()

            ui.separator()
            changed_s, new_s = ui.slider_float("Wax Opacity (sigma)", self.sigma_scale, 0.3, 2.5)
            changed_p, new_p = ui.slider_float("Flame Power", self.flame_power, 0.8, 6.0)
            _, self.exposure = ui.slider_float("Exposure", self.exposure, 0.5, 2.5)
            _, self.enable_flicker = ui.checkbox("Organic Flame Flicker", self.enable_flicker)

            if changed_s or changed_p:
                self.sigma_scale = new_s
                self.flame_power = new_p
                self.reset_accumulation()

    def test_final(self):
        rgb = self.final_rgb_gpu.numpy()
        assert np.isfinite(rgb).all(), "Non-finite candle SSS RGB"
        # Top of candle must be brighter than bottom (volumetric attenuation!)
        top_mask = self.face_centers_np[:, 2] > self.candle_height - 0.12
        bot_mask = self.face_centers_np[:, 2] < 0.12
        assert rgb[top_mask].mean() > rgb[bot_mask].mean(), "Expected top of candle to glow brighter than base"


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
