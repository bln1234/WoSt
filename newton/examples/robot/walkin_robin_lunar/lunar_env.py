# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Lunar high-vacuum thermal BVP modeling & GPU raytraced solar/albedo/IR Robin boundary data (Stage 2)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp

SIGMA_SB = 5.670374419e-8  # Stefan-Boltzmann constant [W / (m^2 K^4)]


@dataclass(frozen=True)
class ThermalMaterial:
    name: str
    alpha_solar: float  # Solar absorptivity
    epsilon_ir: float   # Infrared emissivity
    conductivity: float # Solid thermal conductivity k [W / (m K)]


# Realistic lunar spacecraft thermal coatings / structural materials
MATERIAL_LIBRARY: dict[str, ThermalMaterial] = {
    "mli_gold": ThermalMaterial("MLI Gold Kapton", alpha_solar=0.38, epsilon_ir=0.05, conductivity=5.0),
    "white_radiator": ThermalMaterial("White Thermal Radiator", alpha_solar=0.18, epsilon_ir=0.88, conductivity=25.0),
    "solar_cell": ThermalMaterial("Solar Array Cell", alpha_solar=0.82, epsilon_ir=0.80, conductivity=15.0),
    "titanium_wheel": ThermalMaterial("Titanium Wheel Mesh", alpha_solar=0.52, epsilon_ir=0.35, conductivity=12.0),
    "aluminum_chassis": ThermalMaterial("Anodized Al Frame", alpha_solar=0.42, epsilon_ir=0.65, conductivity=20.0),
    "antenna_dish": ThermalMaterial("High-Gain Antenna", alpha_solar=0.30, epsilon_ir=0.75, conductivity=18.0),
    "electronics_box": ThermalMaterial("Avionics Enclosure", alpha_solar=0.45, epsilon_ir=0.78, conductivity=22.0),
}


def classify_part_material(part_name: str) -> ThermalMaterial:
    name = part_name.lower()
    if "solar" in name or "panel" in name:
        return MATERIAL_LIBRARY["solar_cell"]
    if "wheel" in name or "tire" in name or "hub" in name or "spindle" in name:
        return MATERIAL_LIBRARY["titanium_wheel"]
    if "antenna" in name or "dish" in name:
        return MATERIAL_LIBRARY["antenna_dish"]
    if "controller" in name or "box" in name or "battery" in name or "camera" in name:
        return MATERIAL_LIBRARY["electronics_box"]
    if "radiator" in name or "fender" in name or "seat" in name:
        return MATERIAL_LIBRARY["white_radiator"]
    if "tank" in name or "container" in name or "foil" in name:
        return MATERIAL_LIBRARY["mli_gold"]
    return MATERIAL_LIBRARY["aluminum_chassis"]


@wp.kernel
def compute_lunar_robin_boundary_kernel(
    shadow_mesh_id: wp.uint64,
    verts: wp.array(dtype=wp.vec3),
    tris: wp.array(dtype=wp.vec3i),
    tri_normals: wp.array(dtype=wp.vec3),
    tri_alpha: wp.array(dtype=float),
    tri_eps: wp.array(dtype=float),
    tri_k: wp.array(dtype=float),
    sun_dir: wp.vec3,
    solar_flux: float,
    albedo: float,
    t_ref: float,
    t_sky: float,
    t_ground: float,
    out_mu: wp.array(dtype=float),
    out_h: wp.array(dtype=float),
    out_q_abs: wp.array(dtype=float),
):
    """Compute linearized Robin coefficient mu and known RHS h per triangle via GPU shadow rays."""
    tid = wp.tid()
    if tid >= tris.shape[0]:
        return

    idx = tris[tid]
    centroid = (verts[idx[0]] + verts[idx[1]] + verts[idx[2]]) / 3.0
    n = tri_normals[tid]
    alpha_s = tri_alpha[tid]
    eps_ir = tri_eps[tid]
    k = wp.max(tri_k[tid], 1.0e-3)

    # 1. Direct solar flux with GPU ray-traced self-shadowing
    ndotl = wp.dot(n, sun_dir)
    q_solar = float(0.0)
    if ndotl > 0.0:
        q_ray = wp.mesh_query_ray(shadow_mesh_id, centroid + n * 1.0e-3, sun_dir, 1.0e4)
        if not q_ray.result:
            q_solar = alpha_s * solar_flux * ndotl

    # 2. Lunar regolith view factor (downward-facing surfaces see warm lunar ground)
    vf_ground = wp.clamp(0.5 * (1.0 - n[2]), 0.0, 1.0)
    vf_sky = 1.0 - vf_ground

    sun_elev_sin = wp.max(sun_dir[2], 0.0)
    q_albedo = alpha_s * albedo * solar_flux * sun_elev_sin * vf_ground

    # 3. Linearized radiative heat transfer around T_ref:
    #    eps * sigma * T^4 ~= eps * sigma * (4 T_ref^3 T - 3 T_ref^4)
    #    => h_rad = 4 * eps * sigma * T_ref^3
    #    => mu = h_rad / k
    #    => h_paper = -(q_solar + q_albedo + eps*sigma*(vf_sky*T_sky^4 + vf_ground*T_ground^4 + 3*T_ref^4)) / k
    h_rad = 4.0 * eps_ir * SIGMA_SB * (t_ref * t_ref * t_ref)
    mu = h_rad / k

    t_sky4 = t_sky * t_sky * t_sky * t_sky
    t_gnd4 = t_ground * t_ground * t_ground * t_ground
    t_ref4 = t_ref * t_ref * t_ref * t_ref
    q_env_ir = eps_ir * SIGMA_SB * (vf_sky * t_sky4 + vf_ground * t_gnd4)
    q_lin_offset = 3.0 * eps_ir * SIGMA_SB * t_ref4

    q_total_in = q_solar + q_albedo + q_env_ir + q_lin_offset
    out_mu[tid] = mu
    out_h[tid] = -q_total_in / k
    out_q_abs[tid] = q_solar + q_albedo + q_env_ir


def compute_sun_direction(elevation_deg: float, azimuth_deg: float) -> np.ndarray:
    el = np.deg2rad(elevation_deg)
    az = np.deg2rad(azimuth_deg)
    d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], dtype=np.float32)
    return d / max(float(np.linalg.norm(d)), 1.0e-8)


def evaluate_lunar_boundary_conditions(
    shadow_mesh: wp.Mesh,
    verts: wp.array,
    tris: wp.array,
    tri_normals: wp.array,
    tri_alpha: wp.array,
    tri_eps: wp.array,
    tri_k: wp.array,
    sun_elevation: float = 35.0,
    sun_azimuth: float = 30.0,
    solar_flux: float = 1361.0,
    albedo: float = 0.12,
    t_ref: float = 300.0,
    t_sky: float = 3.0,
    t_ground: float = 320.0,
    device: str | wp.Device = "cuda:0",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-triangle Robin (mu, h, radiant_flux) arrays on GPU."""
    n_tris = tris.shape[0]
    sun_np = compute_sun_direction(sun_elevation, sun_azimuth)
    out_mu = wp.zeros(n_tris, dtype=float, device=device)
    out_h = wp.zeros(n_tris, dtype=float, device=device)
    out_q = wp.zeros(n_tris, dtype=float, device=device)

    wp.launch(
        compute_lunar_robin_boundary_kernel,
        dim=n_tris,
        inputs=[
            shadow_mesh.id,
            verts,
            tris,
            tri_normals,
            tri_alpha,
            tri_eps,
            tri_k,
            wp.vec3(float(sun_np[0]), float(sun_np[1]), float(sun_np[2])),
            float(solar_flux),
            float(albedo),
            float(t_ref),
            float(t_sky),
            float(t_ground),
        ],
        outputs=[out_mu, out_h, out_q],
        device=device,
    )
    wp.synchronize_device(device)
    return out_mu.numpy(), out_h.numpy(), out_q.numpy()
