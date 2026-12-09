# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Lunar Rover Thermal Simulation combining:
- 'Walk on Decomposed Subdomains' (SIGGRAPH 2026 Best Paper) 3D Sparse-Voxel Hybrid Markov-Deterministic Solver
- 'Walkin' Robin' (SIGGRAPH 2024 Best Paper) Monte Carlo Robin Boundary Solver
- OmniLRS Lunar DEM Terrain, 2K PBR Regolith, Vacuum Lighting, 22 Moon Rocks, 3D Earth
- Bekker-Wong Wheel-Soil Terramechanics & Independent WASD Rover Driving

Features:
- Default `--solver decomposed`: Precomputes 3D subdomain transition/absorption operators once on GPU (disk-cached)
  and factorizes (I - Q) via sparse SuperLU. During WASD driving or Sun movement, updates the entire 3D surface
  temperature field deterministically in ~1-2 ms with ZERO Monte Carlo noise at crisp 640x480 HD resolution!
- Press `T` (or UI checkbox) to toggle real-time 3D thermal heatmap directly on the driving 3D rover mesh!
- Switch live in UI between `decomposed` (SIGGRAPH 2026) and `wavefront` (SIGGRAPH 2024) solvers to compare.

Run:
    .\\run_walkin_robin_lunar.ps1 -Viewer gl
"""

from __future__ import annotations

import argparse
import json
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
    build_outer_lunar_horizon,
    build_uv_sphere,
    compute_mesh_normals,
)
from newton.examples.robot.walkin_robin_lunar.benchmarks import run_all_benchmarks
from newton.examples.robot.walkin_robin_lunar.decomposed_solver import DecomposedRobinSolver
from newton.examples.robot.walkin_robin_lunar.deferred_renderer import (
    _INFERNO_STOPS,
    DeferredThermalRenderer,
    append_temperature_colorbar,
    save_figure1_board,
)
from newton.examples.robot.walkin_robin_lunar.lunar_env import (
    classify_part_material,
    evaluate_lunar_boundary_conditions,
)
from newton.examples.robot.walkin_robin_lunar.snch import RobinSNCH
from newton.examples.robot.walkin_robin_lunar.solver import RobinWoStSolver
from newton.examples.robot.wheel_soil.omnilrs_physics import OmniLRSRoverPhysics
from newton.examples.robot.wheel_soil.rover_asset import WHEEL_NAMES, load_rover
from newton.examples.robot.wheel_soil.scm import SoilGrid

ROOT = Path(__file__).resolve().parents[3]


@wp.kernel
def pose_thermal_wheel(
    body_q: wp.array[wp.transform],
    chassis: int,
    wheel: int,
    local_points: wp.array[wp.vec3],
    vertex_ids: wp.array[int],
    view_points: wp.array[wp.vec3],
):
    i = wp.tid()
    wheel_to_chassis = wp.transform_multiply(wp.transform_inverse(body_q[chassis]), body_q[wheel])
    view_points[vertex_ids[i]] = wp.transform_point(wheel_to_chassis, local_points[i])


@wp.kernel
def compute_tri_normals_kernel(
    verts: wp.array[wp.vec3],
    tris: wp.array[wp.vec3i],
    out_normals: wp.array[wp.vec3],
):
    f = wp.tid()
    idx = tris[f]
    v0 = verts[idx[0]]
    v1 = verts[idx[1]]
    v2 = verts[idx[2]]
    c = wp.cross(v1 - v0, v2 - v0)
    clen = wp.length(c)
    if clen > 1.0e-12:
        out_normals[f] = c / clen
    else:
        out_normals[f] = wp.vec3(0.0, 0.0, 1.0)


def _realistic_aerospace_color(part_name: str, base_rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    """Enhance rover part albedo to realistic lunar spacecraft finishes (MLI gold, Ti, Al, white radiator)."""
    lname = part_name.lower()
    if any(k in lname for k in ("tank", "container", "foil", "bag")):
        return (0.76, 0.56, 0.16)  # Kapton Multi-Layer Insulation (MLI) gold foil
    if any(k in lname for k in ("wheel", "tire", "spoke", "hub")):
        return (0.34, 0.33, 0.31)  # Titanium wire-mesh wheel dusted with dark lunar regolith
    if any(k in lname for k in ("antenna", "dish")):
        return (0.78, 0.77, 0.74)  # High-gain metallic mesh / white thermal coating
    if any(k in lname for k in ("fender", "radiator", "seat")):
        return (0.74, 0.74, 0.72)  # White thermal control paint
    if any(k in lname for k in ("solar", "panel")):
        return (0.10, 0.15, 0.28)  # Deep photovoltaic blue-charcoal
    if any(k in lname for k in ("camera", "lens", "cable", "wire", "box", "controller")):
        return (0.18, 0.19, 0.21)  # Dark anodized avionics / kapton harness
    return tuple(float(np.clip(ch * 0.78 + 0.06, 0.08, 0.82)) for ch in base_rgb[:3])


def _make_inferno_1d_texture(n: int = 256) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    r = np.interp(t, _INFERNO_STOPS[:, 0], _INFERNO_STOPS[:, 1])
    g = np.interp(t, _INFERNO_STOPS[:, 0], _INFERNO_STOPS[:, 2])
    b = np.interp(t, _INFERNO_STOPS[:, 0], _INFERNO_STOPS[:, 3])
    row = np.clip(np.stack([r, g, b], axis=-1) * 255.0, 0, 255).astype(np.uint8)
    tex = np.tile(row[None, :, :], (2, 1, 1))
    tex.setflags(write=False)
    return tex


def create_parser() -> argparse.ArgumentParser:
    parser = newton.examples.create_parser()
    parser.set_defaults(num_frames=0, device="cuda:0")
    # Assets
    parser.add_argument("--model", default=str(ROOT / "models/rover_connected_v2/model_connected.glb"))
    parser.add_argument("--dem", default=str(OMNILRS_ASSET_DIR / "dem.npy"))
    parser.add_argument("--regolith-albedo", default=str(OMNILRS_ASSET_DIR / "regolith_albedo_ao_2k.png"))
    parser.add_argument("--regolith-normal", default=str(OMNILRS_ASSET_DIR / "regolith_normal_2k.png"))
    parser.add_argument("--rocks-dir", default=str(OMNILRS_ASSET_DIR / "rocks"))
    parser.add_argument("--earth-texture", default=str(OMNILRS_ASSET_DIR / "earth_clouds.png"))
    parser.add_argument("--results", default=str(ROOT / "outputs/walkin_robin_lunar"))
    # Terrain & Lunar Lighting
    parser.add_argument("--cell-size", type=float, default=0.018)
    parser.add_argument("--dem-downsample", type=int, default=1)
    parser.add_argument("--dem-scale", type=float, default=1.35)
    parser.add_argument("--uv-repeat", type=float, default=4.5)
    parser.add_argument("--num-rocks", type=int, default=22)
    parser.add_argument("--rover-scale", type=float, default=0.55)
    parser.add_argument("--sun-elevation", type=float, default=14.0)
    parser.add_argument("--sun-azimuth", type=float, default=-108.0)
    parser.add_argument("--normal-strength", type=float, default=0.95)
    parser.add_argument("--diffuse-scale", type=float, default=2.4)
    parser.add_argument("--exposure", type=float, default=1.45)
    parser.add_argument("--shadow-radius", type=float, default=1.0)
    parser.add_argument("--shadow-extents", type=float, default=14.0)
    # Bekker-Wong Terramechanics & Rover Dynamics
    parser.add_argument("--rpm", type=float, default=16.0, help="Max wheel target speed [rpm]")
    parser.add_argument("--mass", type=float, default=55.0, help="Total rover mass [kg]")
    parser.add_argument("--wheel-mass", type=float, default=0.85, help="Mass per wheel [kg]")
    parser.add_argument("--gravity", type=float, default=1.62, help="Lunar gravity [m/s^2]")
    parser.add_argument("--kc", type=float, default=1400.0)
    parser.add_argument("--kphi", type=float, default=200000.0)
    parser.add_argument("--sinkage-exponent", type=float, default=1.0)
    parser.add_argument("--cohesion", type=float, default=170.0)
    parser.add_argument("--friction-angle", type=float, default=35.0)
    parser.add_argument("--shear-length", type=float, default=0.018)
    parser.add_argument("--auto-drive", action="store_true", default=False)
    parser.add_argument("--chase-camera", action="store_true", default=False)
    parser.add_argument("--free-camera", action="store_true", default=False)
    # Thermal Solver Selection (Decomposed SIGGRAPH 2026 vs Wavefront SIGGRAPH 2024)
    parser.add_argument(
        "--solver",
        choices=["decomposed", "wavefront"],
        default="decomposed",
        help="'decomposed': SIGGRAPH 2026 3D Subdomain Markov-LU solver (HD noise-free); 'wavefront': GPU MC WoSt",
    )
    parser.add_argument("--decomp-grid", type=int, default=28, help="3D voxel grid resolution along longest rover axis")
    parser.add_argument("--decomp-if-samples", type=int, default=384, help="MC walks per active interface during tabulation")
    parser.add_argument("--decomp-tri-samples", type=int, default=96, help="MC walks per triangle during tabulation")
    parser.add_argument(
        "--decomp-cache",
        default=str(ROOT / ".cache/walkin_robin_decomposed"),
        help="Disk cache directory for precomputed subdomain operators",
    )
    parser.add_argument("--show-3d-thermal", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--thermal-width", type=int, default=640)
    parser.add_argument("--thermal-height", type=int, default=480)
    parser.add_argument("--walks-per-frame", type=int, default=2)
    parser.add_argument("--steps-per-frame", type=int, default=4)
    parser.add_argument("--denoise", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-steps", type=int, default=512)
    parser.add_argument("--epsilon-ratio", type=float, default=0.001)
    parser.add_argument("--solar-flux", type=float, default=1361.0)
    parser.add_argument("--albedo", type=float, default=0.12)
    parser.add_argument("--reference-temperature", type=float, default=300.0)
    parser.add_argument("--sky-temperature", type=float, default=3.0)
    parser.add_argument("--ground-temperature", type=float, default=320.0)
    parser.add_argument("--internal-heat", type=float, default=400.0)
    parser.add_argument("--temp-min", type=float, default=160.0)
    parser.add_argument("--temp-max", type=float, default=400.0)
    parser.add_argument("--export-figure1", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-benchmarks", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--seed", type=int, default=42)
    return parser


class Example:
    """OmniLRS Lunar Scene + Bekker-Wong Driving + Walk on Decomposed Subdomains (Robin) Solver."""

    def __init__(self, viewer, args=None):
        self.args = args or newton.examples.default_args(create_parser())
        args = self.args
        self.viewer = viewer
        self.device = wp.get_device(args.device)
        self.result_dir = Path(args.results)
        self.result_dir.mkdir(parents=True, exist_ok=True)

        self.frame_dt = 1.0 / 60.0
        self.sim_substeps = 34
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0
        self.frame = 0
        self.start_time = time.perf_counter()
        self.chase_camera = bool(args.chase_camera) and not bool(args.free_camera)
        self.show_3d_thermal = bool(args.show_3d_thermal)
        self._3d_thermal_applied = False
        self._3d_thermal_dirty = True
        self._c_prev = False
        self._r_prev = False
        self._t_prev = False
        self.static_logged = False
        self.mesh_frame = -1
        self._last_soil_removed = -1.0

        # ------------------------------------------------------------------
        # 1. Lunar DEM Terrain, Deformable SoilGrid, Horizon, Rocks & Earth
        # ------------------------------------------------------------------
        dem_path = Path(args.dem)
        if not dem_path.exists():
            raise FileNotFoundError(f"Missing OmniLRS DEM: {dem_path}")
        dem_full = np.nan_to_num(np.load(dem_path).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        stride = int(args.dem_downsample)
        if stride > 1:
            ds_r, ds_c = dem_full.shape[0] // stride, dem_full.shape[1] // stride
            dem_full = dem_full[: ds_r * stride, : ds_c * stride].reshape(ds_r, stride, ds_c, stride).mean(axis=(1, 3))
        self.dem = (dem_full - float(np.min(dem_full))) * float(args.dem_scale)
        self.rows, self.cols = self.dem.shape
        self.cell_size = float(args.cell_size) * stride
        self.size_x = (self.cols - 1) * self.cell_size
        self.size_y = (self.rows - 1) * self.cell_size

        soil = SoilGrid(spacing=self.cell_size, length=self.size_x, width=self.size_y)
        soil.initial[:] = self.dem.T
        soil.level[:] = soil.initial
        self.terrain_points = wp.array(soil.points(), dtype=wp.vec3, device=self.device)
        self.terrain_indices = wp.array(soil.triangles.ravel(), dtype=wp.int32, device=self.device)
        self.terrain_normals = wp.empty_like(self.terrain_points)
        uv = np.stack((soil.x / self.size_x + 0.5, soil.y / self.size_y + 0.5), axis=-1)
        self.terrain_uvs = wp.array(uv.reshape(-1, 2) * args.uv_repeat, dtype=wp.vec2, device=self.device)

        h_pts, h_idx, h_nrm, h_uv = build_outer_lunar_horizon(
            inner_half_x=self.size_x / 2.0,
            inner_half_y=self.size_y / 2.0,
            outer_radius=110.0,
            grid_n=180,
            uv_repeat=52.0,
        )
        self.horizon_points = wp.array(h_pts, dtype=wp.vec3, device=self.device)
        self.horizon_indices = wp.array(h_idx, dtype=wp.int32, device=self.device)
        self.horizon_normals = wp.array(h_nrm, dtype=wp.vec3, device=self.device)
        self.horizon_uvs = wp.array(h_uv, dtype=wp.vec2, device=self.device)

        albedo_path = Path(args.regolith_albedo)
        normal_path = Path(args.regolith_normal)
        self.regolith_albedo = (
            np.asarray(Image.open(albedo_path).convert("RGB"), dtype=np.uint8) if albedo_path.exists() else None
        )
        self.regolith_normal = (
            np.asarray(Image.open(normal_path).convert("RGB"), dtype=np.uint8) if normal_path.exists() else None
        )
        if self.regolith_albedo is not None:
            self.regolith_albedo.setflags(write=False)
        if self.regolith_normal is not None:
            self.regolith_normal.setflags(write=False)

        rock_dir = Path(args.rocks_dir)
        rock_files = sorted(rock_dir.glob("rock_*.npz")) if rock_dir.exists() else []
        rng = np.random.default_rng(42)
        self.rocks = []
        for _ in range(args.num_rocks * 4):
            if len(self.rocks) >= args.num_rocks or not rock_files:
                break
            rx = float(rng.uniform(-self.size_x * 0.42, self.size_x * 0.42))
            ry = float(rng.uniform(-self.size_y * 0.42, self.size_y * 0.42))
            if math.hypot(rx, ry) < 1.8:
                continue
            rz = self.sample_height(rx, ry) - 0.03
            scale = float(rng.uniform(0.35, 0.9))
            yaw = float(rng.uniform(0.0, 2.0 * math.pi))
            data = np.load(rock_files[len(self.rocks) % len(rock_files)])
            rv = (data["vertices"].astype(np.float32) * scale).copy()
            ri = data["indices"].astype(np.int32).copy()
            rn = compute_mesh_normals(rv, ri)
            ruv = np.stack([rv[:, 0] * 1.4 + rv[:, 2] * 0.7, rv[:, 1] * 1.4 + rv[:, 2] * 0.7], axis=-1).astype(
                np.float32
            )
            q = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), yaw)
            self.rocks.append(
                {
                    "points": wp.array(rv, dtype=wp.vec3, device=self.device),
                    "indices": wp.array(ri, dtype=wp.int32, device=self.device),
                    "normals": wp.array(rn, dtype=wp.vec3, device=self.device),
                    "uvs": wp.array(ruv, dtype=wp.vec2, device=self.device),
                    "xform": wp.array([wp.transform(wp.vec3(rx, ry, rz), q)], dtype=wp.transform, device=self.device),
                }
            )

        e_pts, e_idx, e_nrm, e_uv = build_uv_sphere(radius=7.0)
        self.earth_points = wp.array(e_pts, dtype=wp.vec3, device=self.device)
        self.earth_indices = wp.array(e_idx, dtype=wp.int32, device=self.device)
        self.earth_normals = wp.array(e_nrm, dtype=wp.vec3, device=self.device)
        self.earth_uvs = wp.array(e_uv, dtype=wp.vec2, device=self.device)
        earth_tex_path = Path(args.earth_texture)
        self.earth_texture = (
            np.asarray(Image.open(earth_tex_path).convert("RGB"), dtype=np.uint8) if earth_tex_path.exists() else None
        )
        self.earth_transform = wp.array(
            [
                wp.transform(
                    wp.vec3(185.0, 22.0, 34.0),
                    wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), math.radians(150.0)),
                )
            ],
            dtype=wp.transform,
            device=self.device,
        )

        # ------------------------------------------------------------------
        # 2. Rover Articulation + Bekker-Wong Wheel-Soil Physics
        # ------------------------------------------------------------------
        parts, geometry = load_rover(Path(args.model))
        geometry = [
            (center * args.rover_scale, radius * args.rover_scale, width * args.rover_scale)
            for center, radius, width in geometry
        ]
        self._build_rover(soil, geometry)

        body_groups: dict[int, list] = {}
        body_slot: dict[int, int] = {}
        thermal_verts_list, thermal_tris_list = [], []
        thermal_alpha_list, thermal_eps_list, thermal_k_list, thermal_src_list = [], [], [], []
        tv_offset = 0

        for name, verts, inds, color in parts:
            slot = WHEEL_NAMES.index(name) if name in WHEEL_NAMES else None
            body = self.chassis if slot is None else self.wheels[slot]
            origin = self.chassis_com if slot is None else geometry[slot][0]
            scaled_verts = (verts.astype(np.float32) * args.rover_scale).astype(np.float32)
            local_body_verts = (scaled_verts - origin).astype(np.float32)
            indices = inds.astype(np.int32)
            normals = compute_mesh_normals(local_body_verts, indices)
            pbr_col = _realistic_aerospace_color(name, color)
            tv_ids = np.arange(tv_offset, tv_offset + len(local_body_verts), dtype=np.int32)
            body_groups.setdefault(body, []).append((local_body_verts, indices, normals, pbr_col, tv_ids))
            body_slot[body] = 4 if slot is None else slot

            rover_frame_verts = (scaled_verts - self.chassis_com).astype(np.float32)
            tris_2d = indices.reshape(-1, 3)
            mat = classify_part_material(name)
            n_f = len(tris_2d)
            thermal_verts_list.append(rover_frame_verts)
            thermal_tris_list.append(tris_2d + tv_offset)
            thermal_alpha_list.append(np.full(n_f, mat.alpha_solar, dtype=np.float32))
            thermal_eps_list.append(np.full(n_f, mat.epsilon_ir, dtype=np.float32))
            thermal_k_list.append(np.full(n_f, mat.conductivity, dtype=np.float32))
            has_heat = any(k in name.lower() for k in ("controller", "box", "battery", "spindle", "motor"))
            src_density = (args.internal_heat / mat.conductivity) if has_heat else 0.0
            thermal_src_list.append(np.full(n_f, src_density, dtype=np.float32))
            tv_offset += len(rover_frame_verts)

        self._inferno_tex = _make_inferno_1d_texture(256)
        self._thermal_unlit_mat = wp.array([wp.vec4(0.75, 0.0, 0.0, 2.0)], dtype=wp.vec4, device=self.device)
        self.rover_parts = []
        self.thermal_wheels = []
        for idx, (body, group) in enumerate(body_groups.items()):
            unique_colors: list[tuple[float, float, float]] = []
            color_to_idx: dict[tuple[float, float, float], int] = {}
            all_verts, all_inds, all_norms, all_uvs, all_tv_ids = [], [], [], [], []
            v_offset = 0
            for vertices, indices, normals, col, tv_ids in group:
                c_key = tuple(round(ch, 4) for ch in col)
                if c_key not in color_to_idx:
                    color_to_idx[c_key] = len(unique_colors)
                    unique_colors.append(col)
                c_idx = color_to_idx[c_key]
                all_verts.append(vertices)
                all_inds.append(indices + v_offset)
                all_norms.append(normals)
                all_uvs.append(np.full((len(vertices), 2), (float(c_idx), 0.5), dtype=np.float32))
                all_tv_ids.append(tv_ids)
                v_offset += len(vertices)

            band = 4
            num_c = len(unique_colors)
            palette_row = np.empty((num_c * band, 3), dtype=np.uint8)
            for c_idx, col in enumerate(unique_colors):
                palette_row[c_idx * band : (c_idx + 1) * band] = np.rint(np.clip(col, 0.0, 1.0) * 255.0).astype(
                    np.uint8
                )
            palette_tex = np.tile(palette_row[None, :, :], (2, 1, 1))
            palette_tex.setflags(write=False)

            uvs = np.concatenate(all_uvs, axis=0)
            uvs[:, 0] = (uvs[:, 0] * band + 0.5 * band) / float(num_c * band)
            slot = body_slot[body]
            is_wheel = slot < 4
            material = wp.vec4(0.78, 0.22, 0.0, 1.0) if is_wheel else wp.vec4(0.36, 0.48, 0.0, 1.0)
            cat_verts = np.concatenate(all_verts, axis=0)
            self.rover_parts.append(
                {
                    "name": f"/rover_body_{idx:02d}",
                    "body": body,
                    "slot": slot,
                    "points": wp.array(cat_verts, dtype=wp.vec3, device=self.device),
                    "indices": wp.array(np.concatenate(all_inds, axis=0), dtype=wp.int32, device=self.device),
                    "normals": wp.array(np.concatenate(all_norms, axis=0), dtype=wp.vec3, device=self.device),
                    "uvs": wp.array(uvs, dtype=wp.vec2, device=self.device),
                    "thermal_uvs": wp.empty(len(cat_verts), dtype=wp.vec2, device=self.device),
                    "tv_ids": np.concatenate(all_tv_ids, axis=0),
                    "texture": palette_tex,
                    "color": wp.array([wp.vec3(1.0, 1.0, 1.0)], dtype=wp.vec3, device=self.device),
                    "material": wp.array([material], dtype=wp.vec4, device=self.device),
                }
            )
            if is_wheel:
                part = self.rover_parts[-1]
                self.thermal_wheels.append(
                    (body, part["points"], wp.array(part["tv_ids"], dtype=int, device=self.device))
                )

        self.id_xform = wp.array([wp.transform_identity()], dtype=wp.transform, device=self.device)
        self.id_scale = wp.array([wp.vec3(1.0)], dtype=wp.vec3, device=self.device)
        self.white_color = wp.array([wp.vec3(1.0, 1.0, 1.0)], dtype=wp.vec3, device=self.device)
        self.terrain_color = wp.array([wp.vec3(0.85, 0.85, 0.86)], dtype=wp.vec3, device=self.device)
        self.rock_color = wp.array([wp.vec3(0.70, 0.70, 0.72)], dtype=wp.vec3, device=self.device)
        self.terrain_material = wp.array([wp.vec4(0.96, 0.0, 0.0, 1.0)], dtype=wp.vec4, device=self.device)
        self.earth_material = wp.array([wp.vec4(0.85, 0.0, 0.0, 1.0)], dtype=wp.vec4, device=self.device)

        self.viewer.set_model(self.model)

        # ------------------------------------------------------------------
        # 3. Vacuum Lunar Photorealistic Lighting + WASD Driving Reservation
        # ------------------------------------------------------------------
        if hasattr(self.viewer, "_cam_speed"):
            self.viewer._cam_speed = 0.0
        self.sun_dir = self._compute_sun_vec()
        if hasattr(self.viewer, "renderer"):
            r = self.viewer.renderer
            r.draw_sky = False
            r.draw_fog = False
            r.sky_upper = (0.0, 0.0, 0.0)
            r.sky_lower = (0.0, 0.0, 0.0)
            r.ambient_sky = (0.015, 0.015, 0.018)
            r.ambient_ground = (0.008, 0.008, 0.010)
            r.spotlight_enabled = False
            r.draw_shadows = True
            r.shadow_radius = float(args.shadow_radius)
            r.shadow_extents = float(args.shadow_extents)
            r.diffuse_scale = float(args.diffuse_scale)
            r.specular_scale = 0.35
            r.exposure = float(args.exposure)
            r.normal_strength = float(args.normal_strength)
            if hasattr(r, "_sun_direction"):
                r._sun_direction = self.sun_dir
            if hasattr(r, "_light_color"):
                r._light_color = (1.0, 0.99, 0.97)

        # ------------------------------------------------------------------
        # 4. Global SNCH + Decomposed Subdomain Solver (SIGGRAPH 2026) & Wavefront
        # ------------------------------------------------------------------
        t_snch = time.perf_counter()
        self.thermal_verts_np = np.vstack(thermal_verts_list).astype(np.float32)
        self.thermal_tris_np = np.vstack(thermal_tris_list).astype(np.int32)
        self.thermal_alpha = wp.array(np.concatenate(thermal_alpha_list), dtype=float, device=self.device)
        self.thermal_eps = wp.array(np.concatenate(thermal_eps_list), dtype=float, device=self.device)
        self.thermal_k = wp.array(np.concatenate(thermal_k_list), dtype=float, device=self.device)
        self.thermal_src_np = np.concatenate(thermal_src_list).astype(np.float32)

        v0 = self.thermal_verts_np[self.thermal_tris_np[:, 0]]
        v1 = self.thermal_verts_np[self.thermal_tris_np[:, 1]]
        v2 = self.thermal_verts_np[self.thermal_tris_np[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        t_norms = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1.0e-12)
        self.thermal_normals_gpu = wp.array(t_norms.astype(np.float32), dtype=wp.vec3, device=self.device)
        self.posed_normals_gpu = wp.clone(self.thermal_normals_gpu)
        self.thermal_verts_gpu = wp.array(self.thermal_verts_np, dtype=wp.vec3, device=self.device)
        self.thermal_tris_gpu = wp.array(self.thermal_tris_np, dtype=wp.vec3i, device=self.device)
        self.thermal_idx_gpu = wp.array(self.thermal_tris_np.reshape(-1), dtype=int, device=self.device)
        self.thermal_shadow_mesh = wp.Mesh(points=self.thermal_verts_gpu, indices=self.thermal_idx_gpu)
        self.thermal_view_mesh = wp.Mesh(points=wp.clone(self.thermal_verts_gpu), indices=self.thermal_idx_gpu)
        self._last_view_wheel_angles = None
        self._last_solve_wheel_angles = self.state_0.joint_q.numpy()[self.wheel_q_indices].copy()

        self.local_sun_dir = self._get_local_sun_dir()
        self.tri_mu_all, self.tri_h_all, self.tri_q_all = self._eval_local_robin(self.local_sun_dir)
        self.global_snch = RobinSNCH(
            self.thermal_verts_np,
            self.thermal_tris_np,
            mu=self.tri_mu_all,
            device=self.device,
        )
        eps = args.epsilon_ratio * max(self.global_snch.bbox_diag, 1.0e-3)
        self.global_solver = RobinWoStSolver(self.global_snch, tri_h=self.tri_h_all, epsilon=eps)
        self.global_solver.set_per_triangle_source(self.thermal_src_np)
        self.snch_build_seconds = time.perf_counter() - t_snch

        self.decomp_solver: DecomposedRobinSolver | None = None
        if args.solver == "decomposed":
            self._ensure_decomposed_solver()

        self.thermal_renderer = DeferredThermalRenderer(
            width=args.thermal_width,
            height=args.thermal_height,
            device=self.device,
        )
        self.last_temp_2d = np.full((args.thermal_height, args.thermal_width), np.nan, dtype=np.float32)
        self.thermal_revision = 0
        self.vis_pixels_gpu: wp.array | None = None
        self.wf_state: dict[str, wp.array] | None = None
        self.preview_rgb: np.ndarray | None = None
        self.frame_times: list[float] = []
        self.last_fps = 0.0
        self._last_local_sun = self.local_sun_dir.copy()

        self._update_chase_camera(force=True)
        mode_info = (
            f"Decomposed 3D ({self.decomp_solver.active_voxels} voxels, {self.decomp_solver.n_interfaces} interfaces, "
            f"{'cached' if self.decomp_solver.from_cache else 'tabulated'} in {self.decomp_solver.precompute_seconds:.2f}s, "
            f"online solve {self.decomp_solver.last_solve_ms:.2f}ms)"
            if self.decomp_solver is not None
            else "GPU Wavefront WoSt"
        )
        print(
            f"[Walkin' Robin + Decomposed Subdomains] {mode_info} | "
            f"View={args.thermal_width}x{args.thermal_height} | WASD: Drive | T: 3D Thermal | C: ChaseCam | R: Reset",
            flush=True,
        )

    def _ensure_decomposed_solver(self) -> DecomposedRobinSolver:
        if self.decomp_solver is None:
            args = self.args
            self.decomp_solver = DecomposedRobinSolver(
                self.global_snch,
                tri_source=self.thermal_src_np,
                grid_res=args.decomp_grid,
                samples_per_interface=args.decomp_if_samples,
                samples_per_triangle=args.decomp_tri_samples,
                cache_dir=args.decomp_cache,
                seed=args.seed,
            )
            self.decomp_solver.solve_online(self.tri_h_all)
            self._3d_thermal_dirty = True
        return self.decomp_solver

    def _compute_sun_vec(self) -> np.ndarray:
        el = math.radians(float(self.args.sun_elevation))
        az = math.radians(float(self.args.sun_azimuth))
        return np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float32)

    def _get_local_sun_dir(self) -> np.ndarray:
        pose = self.body_xforms[self.chassis].numpy()[0]
        local_sun = wp.quat_rotate_inv(wp.quat(*pose[3:]), wp.vec3(*self.sun_dir.tolist()))
        vec = np.array([local_sun[0], local_sun[1], local_sun[2]], dtype=np.float32)
        return vec / max(float(np.linalg.norm(vec)), 1.0e-8)

    def _eval_local_robin(self, local_sun: np.ndarray):
        args = self.args
        el_deg = float(np.rad2deg(np.arcsin(np.clip(local_sun[2], -1.0, 1.0))))
        az_deg = float(np.rad2deg(np.arctan2(local_sun[1], local_sun[0])))
        return evaluate_lunar_boundary_conditions(
            shadow_mesh=self.thermal_view_mesh,
            verts=self.thermal_view_mesh.points,
            tris=self.thermal_tris_gpu,
            tri_normals=self.posed_normals_gpu,
            tri_alpha=self.thermal_alpha,
            tri_eps=self.thermal_eps,
            tri_k=self.thermal_k,
            sun_elevation=el_deg,
            sun_azimuth=az_deg,
            solar_flux=args.solar_flux,
            albedo=args.albedo,
            t_ref=args.reference_temperature,
            t_sky=args.sky_temperature,
            t_ground=args.ground_temperature,
            device=self.device,
        )

    def sample_height(self, x: float, y: float) -> float:
        col_f = float(np.clip((x + self.size_x / 2.0) / self.cell_size, 0.0, self.cols - 1.001))
        row_f = float(np.clip((y + self.size_y / 2.0) / self.cell_size, 0.0, self.rows - 1.001))
        c0, r0 = int(col_f), int(row_f)
        fc, fr = col_f - c0, row_f - r0
        z00, z01 = float(self.dem[r0, c0]), float(self.dem[r0, c0 + 1])
        z10, z11 = float(self.dem[r0 + 1, c0]), float(self.dem[r0 + 1, c0 + 1])
        return (1.0 - fr) * ((1.0 - fc) * z00 + fc * z01) + fr * ((1.0 - fc) * z10 + fc * z11)

    def _spawn_transform(self, geometry) -> wp.transform:
        xy = np.array([center[:2] for center, _, _ in geometry])
        heights = np.array([self.sample_height(x, y) for x, y in xy])
        slope_x, slope_y, _ = np.linalg.lstsq(np.column_stack((xy, np.ones(len(xy)))), heights, rcond=None)[0]
        pitch = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), -math.atan(slope_x))
        roll = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), math.atan(slope_y))
        rotation = wp.mul(pitch, roll)
        clearance = -math.inf
        for center, radius, _ in geometry:
            rotated = wp.quat_rotate(rotation, wp.vec3(*center))
            clearance = max(clearance, self.sample_height(rotated[0], rotated[1]) + radius - rotated[2])
        position = wp.quat_rotate(rotation, wp.vec3(*self.chassis_com)) + wp.vec3(0.0, 0.0, clearance + 0.015)
        return wp.transform(position, rotation)

    def _build_rover(self, soil, geometry):
        args = self.args
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -args.gravity))
        self.chassis_com = np.array([0.0, 0.0, 0.75], dtype=np.float32) * args.rover_scale
        chassis_mass = args.mass - 4 * args.wheel_mass
        dimensions = np.array([2.3, 1.6, 0.55]) * args.rover_scale
        inertia = chassis_mass / 12 * (np.sum(dimensions**2) - dimensions**2)
        self.chassis = builder.add_link(
            xform=self._spawn_transform(geometry),
            mass=chassis_mass,
            inertia=wp.mat33(np.diag(inertia)),
            lock_inertia=True,
            label="rover_chassis",
        )
        joints = [builder.add_joint_free(self.chassis, label="floating_rover")]
        self.wheels = []
        for name, (center, radius, width) in zip(WHEEL_NAMES, geometry, strict=True):
            radial = args.wheel_mass * (0.5 * radius**2 + width**2 / 12)
            axial = args.wheel_mass * radius**2
            wheel = builder.add_link(
                mass=args.wheel_mass,
                inertia=wp.mat33(np.diag([radial, axial, radial])),
                lock_inertia=True,
                label=name,
            )
            self.wheels.append(wheel)
            joints.append(
                builder.add_joint_revolute(
                    self.chassis,
                    wheel,
                    axis=newton.Axis.Y,
                    parent_xform=wp.transform(wp.vec3(*(center - self.chassis_com)), wp.quat_identity()),
                    target_ke=0.0,
                    target_kd=0.0,
                    armature=0.00002 * 80**2,
                    friction=0.0,
                    label=name + "_axle",
                )
            )
        builder.add_articulation(joints, label="lunar_rover")
        self.model = builder.finalize(device=self.device)
        self.wheel_q_indices = self.model.joint_q_start.numpy()[joints[1:]]
        self.control = self.model.control()
        self.solver = newton.solvers.SolverFeatherstone(self.model, angular_damping=0.0)
        self.state_0, self.state_1 = self.model.state(), self.model.state()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)
        self.body_xforms = [self.state_0.body_q[i : i + 1] for i in range(self.model.body_count)]
        parameters = [
            args.kc,
            args.kphi,
            args.sinkage_exponent,
            args.cohesion,
            math.tan(math.radians(args.friction_angle)),
            args.shear_length,
            2e6,
            2e4,
        ]
        self.physics = OmniLRSRoverPhysics(soil, self.wheels, geometry, parameters)
        self.graph = None
        if self.model.device.is_cuda:
            with wp.ScopedCapture() as capture:
                self._advance()
            self.graph = capture.graph

    def _advance(self):
        for k in range(self.sim_substeps):
            self.physics.step(self.state_0, k * self.sim_dt, self.sim_dt)
            self.solver.step(self.state_0, self.state_1, self.control, None, self.sim_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def _reset(self):
        wp.copy(self.state_0.joint_q, self.model.joint_q)
        wp.copy(self.state_0.joint_qd, self.model.joint_qd)
        newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
        self.physics.reset_soil()
        self.mesh_frame = -1
        self._last_soil_removed = -1.0
        self._refresh_thermal_boundary()

    def _poll_keyboard(self) -> None:
        key_down = getattr(self.viewer, "is_key_down", lambda _key: False)
        chase = key_down("c")
        if chase and not self._c_prev:
            self.chase_camera = not self.chase_camera
        self._c_prev = chase

        reset = key_down("r")
        if reset and not self._r_prev:
            self._reset()
        self._r_prev = reset

        toggle_t = key_down("t")
        if toggle_t and not self._t_prev:
            self.show_3d_thermal = not self.show_3d_thermal
            if self.show_3d_thermal:
                self._ensure_decomposed_solver()
            self._3d_thermal_dirty = True
        self._t_prev = toggle_t

        forward = float(key_down("w")) - float(key_down("s"))
        turn = float(key_down("a")) - float(key_down("d"))
        if self.args.auto_drive and forward == 0.0 and turn == 0.0:
            forward = 0.5
            turn = 0.2 * math.sin(self.sim_time * 0.4)
        omega = self.args.rpm * math.pi / 30.0
        right = omega * np.clip(forward + turn, -1.0, 1.0)
        left = omega * np.clip(forward - turn, -1.0, 1.0)
        self.physics.target.assign(np.array([right, left, right, left], dtype=np.float32))

        cam = getattr(self.viewer, "camera", None)
        if not self.chase_camera and cam is not None:
            cam_fwd_in = float(key_down("up")) - float(key_down("down"))
            cam_right_in = float(key_down("right")) - float(key_down("left"))
            cam_up_in = float(key_down("e")) - float(key_down("q"))
            if cam_fwd_in != 0.0 or cam_right_in != 0.0 or cam_up_in != 0.0:
                move_speed = 3.5 * self.frame_dt
                fwd = np.array(cam.get_front(), dtype=np.float32)
                right_v = (
                    np.array(cam.get_right(), dtype=np.float32)
                    if hasattr(cam, "get_right")
                    else np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float32))
                )
                r_norm = float(np.linalg.norm(right_v))
                if r_norm > 1e-6:
                    right_v /= r_norm
                delta = (
                    fwd * cam_fwd_in + right_v * cam_right_in + np.array([0.0, 0.0, cam_up_in], dtype=np.float32)
                ) * move_speed
                new_pos = wp.vec3(
                    float(cam.pos[0] + delta[0]), float(cam.pos[1] + delta[1]), float(cam.pos[2] + delta[2])
                )
                cam.pos = cam._as_vec3(new_pos) if hasattr(cam, "_as_vec3") else new_pos

    def _update_chase_camera(self, force: bool = False) -> None:
        if not (self.chase_camera or force):
            return
        pose = self.body_xforms[self.chassis].numpy()[0]
        heading = wp.quat_rotate(wp.quat(*pose[3:]), wp.vec3(1.0, 0.0, 0.0))
        yaw = math.atan2(heading[1], heading[0])
        cam_pos = wp.vec3(pose[0] - 3.8 * math.cos(yaw), pose[1] - 3.8 * math.sin(yaw), pose[2] + 0.75)
        self.viewer.set_camera(pos=cam_pos, pitch=-7.5, yaw=math.degrees(yaw))

    def _refresh_thermal_boundary(self) -> None:
        self._update_thermal_view_mesh()
        self.local_sun_dir = self._get_local_sun_dir()
        _, self.tri_h_all, self.tri_q_all = self._eval_local_robin(self.local_sun_dir)
        self.global_solver.update_boundary_data(self.tri_h_all)
        if self.decomp_solver is not None:
            self.decomp_solver.solve_online(self.tri_h_all)
            self._3d_thermal_dirty = True
        self._last_local_sun = self.local_sun_dir.copy()
        self._last_solve_wheel_angles = self.state_0.joint_q.numpy()[self.wheel_q_indices].copy()
        self.thermal_revision += 1

    def _update_sun_dir(self) -> None:
        self.sun_dir = self._compute_sun_vec()
        if hasattr(self.viewer, "renderer") and hasattr(self.viewer.renderer, "_sun_direction"):
            self.viewer.renderer._sun_direction = self.sun_dir
        self._refresh_thermal_boundary()

    def step(self):
        self._poll_keyboard()
        self.physics.frame_wrench.zero_()
        self.physics.frame_heat.zero_()
        self.physics.friction_energy.zero_()
        self.physics.clock.fill_(self.sim_time)
        if self.graph is None:
            self._advance()
        else:
            wp.capture_launch(self.graph)
        self.sim_time += self.frame_dt
        self.frame += 1

        cur_local_sun = self._get_local_sun_dir()
        cur_wheel_angles = self.state_0.joint_q.numpy()[self.wheel_q_indices]
        wheel_spin_delta = float(np.max(np.abs(cur_wheel_angles - self._last_solve_wheel_angles)))
        if float(np.dot(cur_local_sun, self._last_local_sun)) < 0.9994 or (
            self.args.solver == "decomposed" and wheel_spin_delta > 0.12
        ):
            self._refresh_thermal_boundary()

    def _update_thermal_view_mesh(self) -> None:
        angles = self.state_0.joint_q.numpy()[self.wheel_q_indices]
        if self._last_view_wheel_angles is not None and np.allclose(
            angles, self._last_view_wheel_angles, atol=1.0e-5, rtol=0.0
        ):
            return
        for body, points, vertex_ids in self.thermal_wheels:
            wp.launch(
                pose_thermal_wheel,
                dim=len(points),
                inputs=[self.state_0.body_q, self.chassis, body, points, vertex_ids],
                outputs=[self.thermal_view_mesh.points],
                device=self.device,
            )
        wp.launch(
            compute_tri_normals_kernel,
            dim=len(self.thermal_tris_np),
            inputs=[self.thermal_view_mesh.points, self.thermal_tris_gpu],
            outputs=[self.posed_normals_gpu],
            device=self.device,
        )
        self.thermal_view_mesh.refit()
        self._last_view_wheel_angles = angles.copy()
        self.thermal_revision += 1

    def _step_thermal_view(self) -> np.ndarray:
        self._update_thermal_view_mesh()
        pose = self.body_xforms[self.chassis].numpy()[0]
        chassis_xform = wp.transform(wp.vec3(*pose[:3].tolist()), wp.quat(*pose[3:].tolist()))
        inv_xform = wp.transform_inverse(chassis_xform)

        cam = getattr(self.viewer, "camera", None)
        if cam is None:
            local_eye = np.array([-2.2, -2.0, 1.3], dtype=np.float32)
            local_target = np.array([0.0, 0.0, 0.05], dtype=np.float32)
            local_up = (0.0, 0.0, 1.0)
            fov = 42.0
        else:
            w_eye = wp.vec3(float(cam.pos[0]), float(cam.pos[1]), float(cam.pos[2]))
            w_fwd = wp.vec3(*[float(c) for c in cam.get_front()])
            w_up = wp.vec3(*[float(c) for c in cam.get_up()])
            l_eye = wp.transform_point(inv_xform, w_eye)
            l_tgt = wp.transform_point(inv_xform, w_eye + w_fwd)
            l_up = wp.quat_rotate(inv_xform.q, w_up)
            local_eye = np.array([l_eye[0], l_eye[1], l_eye[2]], dtype=np.float32)
            local_target = np.array([l_tgt[0], l_tgt[1], l_tgt[2]], dtype=np.float32)
            local_up = (float(l_up[0]), float(l_up[1]), float(l_up[2]))
            fov = float(cam.fov)

        changed = self.thermal_renderer.capture_gbuffer(
            self.thermal_view_mesh,
            local_eye,
            local_target,
            up=local_up,
            fov_deg=fov,
            revision=self.thermal_revision,
            reference_mesh=self.thermal_shadow_mesh,
            quantize_camera=(self.args.solver != "decomposed"),
        )

        if self.args.solver == "decomposed":
            decomp = self._ensure_decomposed_solver()
            rgb, self.last_temp_2d = self.thermal_renderer.render_decomposed_rgb(
                decomp, self.args.temp_min, self.args.temp_max, light_dir=self.local_sun_dir
            )
        else:
            if changed or self.wf_state is None:
                vis_np = np.flatnonzero(self.thermal_renderer.face_ids >= 0).astype(np.int32)
                self.vis_pixels_gpu = wp.array(vis_np, dtype=int, device=self.device)
                self.wf_state = self.global_solver.create_wavefront_state(
                    len(vis_np),
                    paths_per_pixel=self.args.walks_per_frame,
                    seed=self.args.seed + self.thermal_revision * 997,
                )
            if self.vis_pixels_gpu is not None and self.vis_pixels_gpu.shape[0] > 0:
                self.global_solver.step_wavefront_gpu(
                    vis_pixels=self.vis_pixels_gpu,
                    gbuf_pos=self.thermal_renderer.reference_positions,
                    gbuf_normal=self.thermal_renderer.reference_normals,
                    gbuf_face=self.thermal_renderer._face_gpu,
                    wf_state=self.wf_state,
                    accum_temp_sum=self.thermal_renderer.temp_sum_gpu,
                    accum_sample_count=self.thermal_renderer.sample_count_gpu,
                    paths_per_pixel=self.args.walks_per_frame,
                    steps_per_frame=self.args.steps_per_frame,
                    max_total_steps=self.args.max_steps,
                )
                wp.synchronize_device(self.device)
                self.thermal_renderer.sync_gpu_accumulation()
            self.last_temp_2d = self.thermal_renderer.get_temperature_image()
            rgb = self.thermal_renderer.render_rgb_temperature(
                self.args.temp_min, self.args.temp_max, denoise=self.args.denoise, light_dir=self.local_sun_dir
            )

        if self.frame == 5 or self.preview_rgb is None:
            self.preview_rgb = rgb.copy()
        return append_temperature_colorbar(rgb, self.args.temp_min, self.args.temp_max)

    def _sync_3d_rover_thermal_mesh(self) -> None:
        if not self.show_3d_thermal:
            if self._3d_thermal_applied:
                for part in self.rover_parts:
                    self.viewer.log_mesh(
                        part["name"],
                        part["points"],
                        part["indices"],
                        normals=part["normals"],
                        uvs=part["uvs"],
                        texture=part["texture"],
                        color=(1.0, 1.0, 1.0),
                        roughness=0.45,
                        hidden=True,
                    )
                self._3d_thermal_applied = False
            return

        if not self._3d_thermal_dirty and self._3d_thermal_applied:
            return

        decomp = self._ensure_decomposed_solver()
        v_temps = decomp.last_vert_temps
        tmin, tmax = float(self.args.temp_min), float(self.args.temp_max)
        span = max(tmax - tmin, 1.0e-5)

        for part in self.rover_parts:
            ptemps = v_temps[part["tv_ids"]]
            u = np.clip((ptemps - tmin) / span, 0.0, 1.0)
            uv_np = np.column_stack([(u * 255.0 + 0.5) / 256.0, np.full(len(u), 0.5, dtype=np.float32)]).astype(
                np.float32
            )
            part["thermal_uvs"].assign(uv_np)
            self.viewer.log_mesh(
                part["name"],
                part["points"],
                part["indices"],
                normals=part["normals"],
                uvs=part["thermal_uvs"],
                texture=self._inferno_tex,
                color=(1.0, 1.0, 1.0),
                roughness=0.75,
                hidden=True,
            )
        self._3d_thermal_applied = True
        self._3d_thermal_dirty = False

    def render(self):
        t0 = time.perf_counter()
        self._update_chase_camera()
        self.viewer.begin_frame(self.sim_time)

        rgb_with_bar = self._step_thermal_view()

        if self.args.viewer != "null":
            import inspect

            _supports_normal_tex = "normal_texture" in inspect.signature(self.viewer.log_mesh).parameters
            normal_map = {"normal_texture": self.regolith_normal} if (self.args.viewer == "gl" and _supports_normal_tex) else {}
            if self.mesh_frame != self.frame:
                soil_removed = float(self.physics.volumes.numpy()[:, 0].sum())
                if self._last_soil_removed < 0.0 or soil_removed != self._last_soil_removed:
                    self.physics.update_mesh(self.terrain_points, self.terrain_normals)
                    self.viewer.log_mesh(
                        "/lunar_terrain_mesh",
                        self.terrain_points,
                        self.terrain_indices,
                        normals=self.terrain_normals,
                        uvs=self.terrain_uvs,
                        texture=self.regolith_albedo,
                        color=(1.0, 1.0, 1.0),
                        roughness=0.96,
                        hidden=True,
                        backface_culling=False,
                        **normal_map,
                    )
                    self._last_soil_removed = soil_removed
                self.mesh_frame = self.frame

            if not self.static_logged:
                self.viewer.log_mesh(
                    "/lunar_horizon_mesh",
                    self.horizon_points,
                    self.horizon_indices,
                    normals=self.horizon_normals,
                    uvs=self.horizon_uvs,
                    texture=self.regolith_albedo,
                    **normal_map,
                    color=(1.0, 1.0, 1.0),
                    roughness=0.96,
                    hidden=True,
                    backface_culling=False,
                )
                for idx, rock in enumerate(self.rocks):
                    self.viewer.log_mesh(
                        f"/lunar_rock_mesh_{idx:02d}",
                        rock["points"],
                        rock["indices"],
                        normals=rock["normals"],
                        uvs=rock["uvs"],
                        texture=self.regolith_albedo,
                        **normal_map,
                        color=(1.0, 1.0, 1.0),
                        roughness=0.94,
                        hidden=True,
                    )
                self.viewer.log_mesh(
                    "/lunar_earth_mesh",
                    self.earth_points,
                    self.earth_indices,
                    normals=self.earth_normals,
                    uvs=self.earth_uvs,
                    texture=self.earth_texture,
                    color=(1.0, 1.0, 1.0),
                    roughness=0.85,
                    hidden=True,
                )
                for part in self.rover_parts:
                    self.viewer.log_mesh(
                        part["name"],
                        part["points"],
                        part["indices"],
                        normals=part["normals"],
                        uvs=part["uvs"],
                        texture=part["texture"],
                        color=(1.0, 1.0, 1.0),
                        roughness=0.45,
                        hidden=True,
                    )
                self.viewer.log_instances(
                    "/lunar_terrain",
                    "/lunar_terrain_mesh",
                    self.id_xform,
                    self.id_scale,
                    self.terrain_color,
                    self.terrain_material,
                )
                self.viewer.log_instances(
                    "/lunar_horizon",
                    "/lunar_horizon_mesh",
                    self.id_xform,
                    self.id_scale,
                    self.terrain_color,
                    self.terrain_material,
                )
                for idx, rock in enumerate(self.rocks):
                    self.viewer.log_instances(
                        f"/lunar_rock_{idx:02d}",
                        f"/lunar_rock_mesh_{idx:02d}",
                        rock["xform"],
                        self.id_scale,
                        self.rock_color,
                        self.terrain_material,
                    )
                self.viewer.log_instances(
                    "/lunar_earth",
                    "/lunar_earth_mesh",
                    self.earth_transform,
                    self.id_scale,
                    self.white_color,
                    self.earth_material,
                )
                self.static_logged = True

            self._sync_3d_rover_thermal_mesh()

            for idx, part in enumerate(self.rover_parts):
                self.viewer.log_instances(
                    f"/rover_inst_{idx:02d}",
                    part["name"],
                    self.body_xforms[part["body"]],
                    self.id_scale,
                    part["color"],
                    self._thermal_unlit_mat if self.show_3d_thermal else part["material"],
                )

            self.viewer.log_image("Walkin' Robin Temperature [K]", rgb_with_bar)

        dt = time.perf_counter() - t0
        self.frame_times.append(dt)
        self.last_fps = 1.0 / max(dt, 1.0e-6)
        self.viewer.end_frame()

    def show_panel(self, ui):
        if ui.collapsing_header("Lunar Driving & Lighting", ui.TreeNodeFlags_.default_open.value):
            ui.text("WASD: Drive | Mouse + Arrows/QE: Move Camera | T: 3D Thermal | C: ChaseCam | R: Reset")
            changed, chase = ui.checkbox("Chase Camera (follow rover)", self.chase_camera)
            if changed:
                self.chase_camera = chase
            if hasattr(self.viewer, "renderer"):
                r = self.viewer.renderer
                _, r.normal_strength = ui.slider_float("Normal Strength", float(r.normal_strength), 0.0, 3.0)
                _, r.diffuse_scale = ui.slider_float("Sun Intensity", float(r.diffuse_scale), 0.5, 5.0)
                _, r.exposure = ui.slider_float("Exposure", float(r.exposure), 0.5, 3.0)
                changed, elev = ui.slider_float("Sun Elevation (deg)", float(self.args.sun_elevation), 3.0, 60.0)
                if changed:
                    self.args.sun_elevation = elev
                    self._update_sun_dir()
                changed, az = ui.slider_float("Sun Azimuth (deg)", float(self.args.sun_azimuth), -180.0, 180.0)
                if changed:
                    self.args.sun_azimuth = az
                    self._update_sun_dir()

        if ui.collapsing_header("Hybrid Subdomain + Robin Thermal", ui.TreeNodeFlags_.default_open.value):
            ui.text(f"Live FPS: {self.last_fps:.1f} FPS ({1000.0 / max(self.last_fps, 1e-3):.1f} ms)")
            use_decomp = self.args.solver == "decomposed"
            changed, use_decomp_new = ui.checkbox("Use Decomposed Subdomains (SIGGRAPH 2026)", use_decomp)
            if changed:
                self.args.solver = "decomposed" if use_decomp_new else "wavefront"
                if use_decomp_new:
                    self._ensure_decomposed_solver()
                self.thermal_revision += 1

            changed, show3d = ui.checkbox("Show 3D Rover Thermal Overlay (T)", self.show_3d_thermal)
            if changed:
                self.show_3d_thermal = show3d
                if show3d:
                    self._ensure_decomposed_solver()
                self._3d_thermal_dirty = True

            if self.args.solver == "decomposed" and self.decomp_solver is not None:
                ds = self.decomp_solver
                ui.text(f"Subdomains: {ds.active_voxels} voxels | {ds.n_interfaces} interfaces")
                ui.text(f"Online LU Solve: {ds.last_solve_ms:.2f} ms (0 MC noise!)")
            else:
                changed, dn = ui.checkbox("Edge-Preserving Denoise & Hole-Fill", self.args.denoise)
                if changed:
                    self.args.denoise = dn

            valid = np.isfinite(self.last_temp_2d)
            if np.any(valid):
                ui.text(
                    f"Visible T: {float(np.nanmin(self.last_temp_2d)):.1f} .. "
                    f"{float(np.nanmax(self.last_temp_2d)):.1f} K"
                )

    def save_outputs(self) -> dict:
        if self.args.solver == "decomposed":
            decomp = self._ensure_decomposed_solver()
            sol_rgb, temp = self.thermal_renderer.render_decomposed_rgb(
                decomp, self.args.temp_min, self.args.temp_max, light_dir=self.local_sun_dir
            )
        else:
            sol_rgb = self.thermal_renderer.render_rgb_temperature(
                self.args.temp_min, self.args.temp_max, denoise=self.args.denoise, light_dir=self.local_sun_dir
            )
            temp = self.thermal_renderer.get_temperature_image()

        Image.fromarray(
            append_temperature_colorbar(sol_rgb, self.args.temp_min, self.args.temp_max)
        ).save(self.result_dir / "panorama_thermal.png")

        if self.args.export_figure1:
            gbuf_imgs = self.thermal_renderer.render_gbuffer_visualizations(
                self.tri_q_all, self.tri_mu_all, self.local_sun_dir
            )
            prev_rgb = self.preview_rgb if self.preview_rgb is not None else sol_rgb
            save_figure1_board(
                self.result_dir / "figure1_lunar_rover_board.png",
                gbuf_imgs=gbuf_imgs,
                preview_rgb=prev_rgb,
                solution_rgb=sol_rgb,
                closeups=[],
            )

        valid = np.isfinite(temp)
        steady_times = self.frame_times[1:] if len(self.frame_times) > 1 else self.frame_times
        avg_ms = float(np.mean(steady_times) * 1000.0) if steady_times else 0.0
        summary = {
            "device": str(self.device),
            "solver": self.args.solver,
            "thermal_resolution": [self.args.thermal_width, self.args.thermal_height],
            "dem_shape": [self.rows, self.cols],
            "rocks": len(self.rocks),
            "triangles": len(self.thermal_tris_np),
            "snch_nodes": len(self.global_snch.node_bmin_np),
            "snch_build_seconds": self.snch_build_seconds,
            "decomp_voxels": self.decomp_solver.active_voxels if self.decomp_solver else None,
            "decomp_interfaces": self.decomp_solver.n_interfaces if self.decomp_solver else None,
            "decomp_precompute_seconds": self.decomp_solver.precompute_seconds if self.decomp_solver else None,
            "decomp_from_cache": self.decomp_solver.from_cache if self.decomp_solver else None,
            "decomp_online_solve_ms": self.decomp_solver.last_solve_ms if self.decomp_solver else None,
            "frames": self.frame,
            "avg_steady_frame_ms": avg_ms,
            "steady_fps": 1000.0 / max(avg_ms, 1.0e-6) if steady_times else 0.0,
            "min_temp_K": float(np.nanmin(temp)) if valid.any() else None,
            "max_temp_K": float(np.nanmax(temp)) if valid.any() else None,
            "mean_temp_K": float(np.nanmean(temp)) if valid.any() else None,
            "soil_removed_m3": float(self.physics.volumes.numpy()[:, 0].sum()),
        }
        (self.result_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("[Walkin' Robin + Decomposed Subdomains] Summary:", json.dumps(summary, indent=2), flush=True)
        return summary


def main():
    parser = create_parser()
    args, _ = parser.parse_known_args()
    if (args.viewer != "gl" or args.headless or args.test) and args.num_frames == 0:
        parser.set_defaults(num_frames=60)
    viewer, args = newton.examples.init(parser)

    if args.run_benchmarks:
        print("[Walkin' Robin Lunar] Running validation benchmarks (incl. Decomposed Subdomains)...", flush=True)
        report = run_all_benchmarks(Path(args.results) / "benchmarks", device=args.device)
        print(json.dumps(report, indent=2), flush=True)

    example = Example(viewer, args)
    interactive = args.viewer == "gl" and not args.headless and not args.test
    if hasattr(viewer, "hide_loading_splash"):
        viewer.hide_loading_splash()
    if interactive:
        viewer._paused = False
        viewer.show_ui = True
        viewer.register_ui_callback(example.show_panel, position="panel")
    try:
        completed = False
        while viewer.is_running() and (interactive or not completed):
            if not completed and viewer.should_step():
                example.step()
            example.render()
            if args.num_frames > 0 and example.frame >= args.num_frames and not completed:
                completed = True
    finally:
        example.save_outputs()
        viewer.close()


if __name__ == "__main__":
    main()
