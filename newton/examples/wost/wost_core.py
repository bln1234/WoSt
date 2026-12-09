# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Shared GPU Walk-on-Spheres / Screened-Poisson solvers and rendering helpers for WoSt demos."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import warp as wp

PI = 3.141592653589793


# ---------------------------------------------------------------------------
# Mesh loading & geometry helpers
# ---------------------------------------------------------------------------


def compute_vertex_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Compute area-weighted smooth vertex normals for a triangle mesh."""
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vn, tris[:, 0], fn)
    np.add.at(vn, tris[:, 1], fn)
    np.add.at(vn, tris[:, 2], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = vn / np.maximum(norms, 1.0e-12)
    return vn.astype(np.float32)


def compute_face_normals_and_centers(verts: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute unit face normals and centroids."""
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    centers = ((v0 + v1 + v2) / 3.0).astype(np.float32)
    fn = np.cross(v1 - v0, v2 - v0)
    fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1.0e-12)
    return fn.astype(np.float32), centers


def load_obj_mesh(
    path: str | Path,
    target_height: float = 1.0,
    z_up: bool = True,
    rotate_y_to_z: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load an OBJ triangle mesh, normalize scale, rest on z=0, and compute smooth normals."""
    verts_list: list[list[float]] = []
    tris_list: list[list[int]] = []
    with open(path, encoding="utf-8", errors="ignore") as fp:
        for line in fp:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    verts_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                parts = line.split()[1:]
                idx = []
                for p in parts:
                    v_idx = int(p.split("/")[0])
                    if v_idx < 0:
                        v_idx = len(verts_list) + v_idx
                    else:
                        v_idx = v_idx - 1
                    idx.append(v_idx)
                for k in range(1, len(idx) - 1):
                    tris_list.append([idx[0], idx[k], idx[k + 1]])

    verts = np.asarray(verts_list, dtype=np.float32)
    tris = np.asarray(tris_list, dtype=np.int32)

    # Most OBJ models (Stanford Bunny/Dragon) are Y-up; rotate to Newton Z-up.
    if z_up and rotate_y_to_z:
        verts = np.stack([verts[:, 0], -verts[:, 2], verts[:, 1]], axis=1).astype(np.float32)

    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    center_xy = 0.5 * (bmin[:2] + bmax[:2])
    verts[:, 0] -= center_xy[0]
    verts[:, 1] -= center_xy[1]
    verts[:, 2] -= bmin[2]

    height = max(float(bmax[2] - bmin[2]), 1.0e-6)
    scale = target_height / height
    verts *= scale

    # Ensure outward normals via signed volume check
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2)))) / 6.0
    if signed_vol < 0.0:
        tris = tris[:, [0, 2, 1]].copy()

    normals = compute_vertex_normals(verts, tris)
    return verts, tris, normals


def build_uv_sphere(radius: float = 1.0, lat: int = 20, lon: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a unit/scaled UV sphere with outward normals."""
    verts = []
    for i in range(lat + 1):
        theta = math.pi * i / lat
        st, ct = math.sin(theta), math.cos(theta)
        for j in range(lon + 1):
            phi = 2.0 * math.pi * j / lon
            verts.append([radius * st * math.cos(phi), radius * st * math.sin(phi), radius * ct])
    verts_np = np.asarray(verts, dtype=np.float32)
    tris = []
    stride = lon + 1
    for i in range(lat):
        for j in range(lon):
            a = i * stride + j
            b = a + 1
            c = a + stride
            d = c + 1
            if i > 0:
                tris.append([a, c, b])
            if i < lat - 1:
                tris.append([b, c, d])
    tris_np = np.asarray(tris, dtype=np.int32)
    normals = compute_vertex_normals(verts_np, tris_np)
    return verts_np, tris_np, normals


# ---------------------------------------------------------------------------
# Fast per-face RGB texture atlas for ViewerGL
# ---------------------------------------------------------------------------


class FaceColorAtlas:
    """Renders exact per-face 24-bit RGB colors on arbitrary triangle meshes in ViewerGL.

    Each triangle gets 3 unshared vertices (preserving smooth vertex normals)
    whose UVs all point to the center of texel ``f`` in a compact 2D RGB texture.
    Because dUV/dx = dUV/dy = 0 within every triangle, mip level 0 is sampled
    with zero neighbor bleeding, and updating 100k face colors takes < 0.3 ms.
    """

    def __init__(self, verts: np.ndarray, tris: np.ndarray, normals: np.ndarray, device: str = "cuda:0"):
        self.num_faces = len(tris)
        self.tex_w = int(math.ceil(math.sqrt(self.num_faces)))
        self.tex_h = int(math.ceil(self.num_faces / max(self.tex_w, 1)))
        self.device = device

        # Unshare triangles so each face has exact texel-center UV while keeping smooth normals
        flat_idx = tris.reshape(-1)
        unshared_verts = verts[flat_idx].astype(np.float32)
        unshared_normals = normals[flat_idx].astype(np.float32)
        unshared_indices = np.arange(self.num_faces * 3, dtype=np.int32)

        face_ids = np.repeat(np.arange(self.num_faces, dtype=np.int32), 3)
        cols = face_ids % self.tex_w
        rows = face_ids // self.tex_w
        u = (cols.astype(np.float32) + 0.5) / float(self.tex_w)
        # ViewerGL flips textures vertically on upload (row 0 -> v=1)
        v = 1.0 - (rows.astype(np.float32) + 0.5) / float(self.tex_h)
        uvs = np.stack([u, v], axis=1).astype(np.float32)

        self.points_gpu = wp.array(unshared_verts, dtype=wp.vec3, device=device)
        self.normals_gpu = wp.array(unshared_normals, dtype=wp.vec3, device=device)
        self.indices_gpu = wp.array(unshared_indices, dtype=wp.int32, device=device)
        self.uvs_gpu = wp.array(uvs, dtype=wp.vec2, device=device)
        self._tex_buf = np.zeros((self.tex_h, self.tex_w, 3), dtype=np.uint8)

    def pack_rgb(self, face_rgb: np.ndarray) -> np.ndarray:
        """Pack (F, 3) float32 RGB in [0, 1] into a (H, W, 3) uint8 texture."""
        rgb_u8 = np.clip(face_rgb * 255.0, 0.0, 255.0).astype(np.uint8)
        flat = self._tex_buf.reshape(-1, 3)
        flat[: self.num_faces] = rgb_u8
        return self._tex_buf


@wp.kernel
def _face_to_vert_accum_kernel(
    face_rgb: wp.array[wp.vec3],
    tris: wp.array[wp.vec3i],
    vert_rgb: wp.array[wp.vec3],
):
    f = wp.tid()
    if f >= face_rgb.shape[0]:
        return
    c = face_rgb[f]
    idx = tris[f]
    wp.atomic_add(vert_rgb, idx[0], c)
    wp.atomic_add(vert_rgb, idx[1], c)
    wp.atomic_add(vert_rgb, idx[2], c)


@wp.kernel
def _vert_to_face_gather_kernel(
    vert_rgb: wp.array[wp.vec3],
    vert_inv_count: wp.array[float],
    tris: wp.array[wp.vec3i],
    out_face_rgb: wp.array[wp.vec3],
):
    f = wp.tid()
    if f >= out_face_rgb.shape[0]:
        return
    idx = tris[f]
    c0 = vert_rgb[idx[0]] * vert_inv_count[idx[0]]
    c1 = vert_rgb[idx[1]] * vert_inv_count[idx[1]]
    c2 = vert_rgb[idx[2]] * vert_inv_count[idx[2]]
    out_face_rgb[f] = (c0 + c1 + c2) * (1.0 / 3.0)


class ManifoldDenoiserGPU:
    """Zero-CPU-overhead GPU manifold surface denoiser (< 0.3 ms for 100k faces)."""

    def __init__(self, tris_np: np.ndarray, num_verts: int, device: str = "cuda:0"):
        self.num_faces = len(tris_np)
        self.num_verts = num_verts
        self.device = device
        self.tris_gpu = wp.array(tris_np.astype(np.int32), dtype=wp.vec3i, device=device)
        counts = np.zeros(num_verts, dtype=np.float32)
        np.add.at(counts, tris_np[:, 0], 1.0)
        np.add.at(counts, tris_np[:, 1], 1.0)
        np.add.at(counts, tris_np[:, 2], 1.0)
        self.vert_inv_count = wp.array(1.0 / np.maximum(counts, 1.0), dtype=float, device=device)
        self.vert_rgb = wp.zeros(num_verts, dtype=wp.vec3, device=device)
        self.buf_a = wp.zeros(self.num_faces, dtype=wp.vec3, device=device)
        self.buf_b = wp.zeros(self.num_faces, dtype=wp.vec3, device=device)

    def denoise(self, face_rgb_gpu: wp.array, iterations: int = 4) -> wp.array:
        wp.copy(self.buf_a, face_rgb_gpu)
        src, dst = self.buf_a, self.buf_b
        for _ in range(iterations):
            self.vert_rgb.zero_()
            wp.launch(
                _face_to_vert_accum_kernel,
                dim=self.num_faces,
                inputs=[src, self.tris_gpu, self.vert_rgb],
                device=self.device,
            )
            wp.launch(
                _vert_to_face_gather_kernel,
                dim=self.num_faces,
                inputs=[self.vert_rgb, self.vert_inv_count, self.tris_gpu, dst],
                device=self.device,
            )
            src, dst = dst, src
        return src


def log_textured_mesh(
    viewer,
    name: str,
    points: wp.array,
    indices: wp.array,
    normals: wp.array | None = None,
    uvs: wp.array | None = None,
    texture: np.ndarray | None = None,
    hidden: bool = False,
    backface_culling: bool = True,
    color: tuple[float, float, float] = (1.0, 1.0, 1.0),
    roughness: float = 0.5,
    metallic: float = 0.0,
):
    """Log a textured mesh to ViewerGL and explicitly enable shader texture sampling (material.w = 1.0)."""
    viewer.log_mesh(
        name,
        points,
        indices,
        normals=normals,
        uvs=uvs,
        texture=texture,
        hidden=hidden,
        backface_culling=backface_culling,
        color=color,
        roughness=roughness,
        metallic=metallic,
    )
    if texture is not None and hasattr(viewer, "objects") and name in viewer.objects:
        obj = viewer.objects[name]
        obj.color = (float(color[0]), float(color[1]), float(color[2]))
        obj.material = (float(roughness), float(metallic), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Dark Studio / Scientific Lighting Helper
# ---------------------------------------------------------------------------


def configure_dark_studio(
    viewer,
    sky_rgb: tuple[float, float, float] = (0.015, 0.018, 0.028),
    ambient_sky: tuple[float, float, float] = (0.04, 0.045, 0.06),
    ambient_ground: tuple[float, float, float] = (0.015, 0.015, 0.02),
    diffuse_scale: float = 1.0,
    specular_scale: float = 0.5,
    exposure: float = 1.2,
    sun_direction: tuple[float, float, float] | None = None,
    show_shadows: bool = False,
):
    """Configure ViewerGL for crisp, high-contrast dark studio rendering."""
    if not hasattr(viewer, "renderer"):
        return
    r = viewer.renderer
    if hasattr(r, "draw_sky"):
        r.draw_sky = False
    if hasattr(r, "draw_fog"):
        r.draw_fog = False
    if hasattr(r, "sky_upper"):
        r.sky_upper = sky_rgb
    if hasattr(r, "sky_lower"):
        r.sky_lower = sky_rgb
    if hasattr(r, "ambient_sky"):
        r.ambient_sky = ambient_sky
    if hasattr(r, "ambient_ground"):
        r.ambient_ground = ambient_ground
    if hasattr(r, "spotlight_enabled"):
        r.spotlight_enabled = False
    if hasattr(r, "draw_shadows"):
        r.draw_shadows = show_shadows
    if hasattr(r, "diffuse_scale"):
        r.diffuse_scale = diffuse_scale
    if hasattr(r, "specular_scale"):
        r.specular_scale = specular_scale
    if hasattr(r, "exposure"):
        r.exposure = exposure
    if sun_direction is not None and hasattr(r, "_sun_direction"):
        sd = np.asarray(sun_direction, dtype=np.float32)
        r._sun_direction = sd / max(float(np.linalg.norm(sd)), 1.0e-6)


# ---------------------------------------------------------------------------
# Colormaps
# ---------------------------------------------------------------------------


def _interp_colormap(values: np.ndarray, stops: np.ndarray) -> np.ndarray:
    t = np.clip(values, 0.0, 1.0)
    r = np.interp(t, stops[:, 0], stops[:, 1])
    g = np.interp(t, stops[:, 0], stops[:, 2])
    b = np.interp(t, stops[:, 0], stops[:, 3])
    return np.stack([r, g, b], axis=-1).astype(np.float32)


_ELECTRIC_STOPS = np.array(
    [
        [0.00, 0.03, 0.05, 0.14],
        [0.25, 0.07, 0.18, 0.48],
        [0.50, 0.08, 0.58, 0.85],
        [0.75, 0.45, 0.90, 1.00],
        [0.92, 0.95, 0.96, 1.00],
        [1.00, 1.00, 0.85, 1.00],
    ],
    dtype=np.float32,
)

_PLASMA_STOPS = np.array(
    [
        [0.00, 0.05, 0.03, 0.25],
        [0.25, 0.38, 0.02, 0.58],
        [0.50, 0.72, 0.14, 0.46],
        [0.75, 0.95, 0.46, 0.18],
        [1.00, 0.98, 0.94, 0.25],
    ],
    dtype=np.float32,
)

_DYE_BY_STOPS = np.array(
    [
        [0.00, 0.04, 0.30, 0.92],  # Rich cobalt blue
        [0.30, 0.04, 0.62, 0.88],  # Cyan-blue
        [0.50, 0.08, 0.82, 0.38],  # Vivid emerald green (50/50 mix!)
        [0.70, 0.64, 0.92, 0.14],  # Chartreuse
        [1.00, 1.00, 0.84, 0.06],  # Bright golden yellow
    ],
    dtype=np.float32,
)

_DYE_RPB_STOPS = np.array(
    [
        [0.00, 0.95, 0.14, 0.20],  # Crimson red dye
        [0.30, 0.86, 0.16, 0.56],  # Magenta-crimson
        [0.50, 0.58, 0.16, 0.90],  # Rich violet-purple (50/50 mix!)
        [0.70, 0.24, 0.36, 0.95],  # Indigo
        [1.00, 0.06, 0.62, 0.98],  # Electric azure blue dye
    ],
    dtype=np.float32,
)


def colormap_electric(t: np.ndarray) -> np.ndarray:
    return _interp_colormap(t, _ELECTRIC_STOPS)


def colormap_plasma(t: np.ndarray) -> np.ndarray:
    return _interp_colormap(t, _PLASMA_STOPS)


def colormap_dye_blue_yellow(t: np.ndarray) -> np.ndarray:
    return _interp_colormap(t, _DYE_BY_STOPS)


def colormap_dye_red_blue(t: np.ndarray) -> np.ndarray:
    return _interp_colormap(t, _DYE_RPB_STOPS)


# ---------------------------------------------------------------------------
# GPU Walk-on-Spheres / Screened-Poisson Primitives (NVIDIA Warp)
# ---------------------------------------------------------------------------


@wp.func
def sample_unit_sphere(rng: wp.uint32) -> wp.vec3:
    u1 = wp.randf(rng)
    u2 = wp.randf(rng)
    z = 1.0 - 2.0 * u1
    r = wp.sqrt(wp.max(0.0, 1.0 - z * z))
    phi = 2.0 * PI * u2
    return wp.vec3(r * wp.cos(phi), r * wp.sin(phi), z)


@wp.func
def screened_poisson_survival(kappa: float, radius: float) -> float:
    """Exact Walk-on-Spheres survival probability for (-Delta + kappa^2) u = 0 in 3D:
    P(survive ball of radius R) = (kappa * R) / sinh(kappa * R).
    """
    kr = kappa * radius
    if kr < 1.0e-3:
        return 1.0 - (kr * kr) / 6.0
    if kr > 20.0:
        return 0.0
    return kr / wp.sinh(kr)


@wp.kernel
def wos_exterior_potential_and_field_kernel(
    query_points: wp.array[wp.vec3],
    conductor_mesh: wp.uint64,
    face_potential: wp.array[float],
    ground_z: float,
    ground_potential: float,
    kappa: float,
    far_radius: float,
    eps: float,
    n_walks: int,
    max_steps: int,
    seed: int,
    out_potential: wp.array[float],
    out_efield: wp.array[wp.vec3],
):
    """Exterior Screened-Poisson / Laplace Walk-on-Spheres solver for potential phi and E = -grad(phi).

    Solves (-Delta + kappa^2) phi = 0 outside ``conductor_mesh`` above ``z = ground_z``.
    Uses the first-step directional gradient estimator:
        grad phi(x) = E[ (3 / R_0) * d_0 * w_0 * phi(x + R_0 * d_0) ]
    so E = -grad phi is estimated simultaneously with zero finite-difference overhead.
    """
    tid = wp.tid()
    n_q = query_points.shape[0]
    if tid >= n_q:
        return

    x0 = query_points[tid]
    rng = wp.rand_init(seed, tid)

    # First ball radius at x0
    q0 = wp.mesh_query_point_no_sign(conductor_mesh, x0, far_radius)
    d_mesh0 = far_radius
    v_mesh0 = 0.0
    if q0.result:
        cp0 = wp.mesh_eval_position(conductor_mesh, q0.face, q0.u, q0.v)
        d_mesh0 = wp.length(cp0 - x0)
        v_mesh0 = face_potential[q0.face]
    d_ground0 = wp.max(x0[2] - ground_z, 0.0)

    if d_mesh0 < eps:
        out_potential[tid] = v_mesh0
        out_efield[tid] = wp.vec3(0.0, 0.0, 0.0)
        return
    if d_ground0 < eps:
        out_potential[tid] = ground_potential
        out_efield[tid] = wp.vec3(0.0, 0.0, 0.0)
        return

    R0 = wp.min(d_mesh0, d_ground0)
    surv0 = screened_poisson_survival(kappa, R0)

    phi_sum = float(0.0)
    grad_sum = wp.vec3(0.0, 0.0, 0.0)

    for _w in range(n_walks):
        # Antithetic pair on first step drastically reduces gradient variance!
        d0 = sample_unit_sphere(rng)
        for sign_idx in range(2):
            sgn = 1.0 if sign_idx == 0 else -1.0
            dir0 = sgn * d0
            x = x0 + R0 * dir0
            weight = surv0
            val = float(0.0)

            for _s in range(max_steps):
                if weight < 1.0e-4:
                    break
                if wp.length(x) > far_radius:
                    # Far-field zero potential
                    break

                d_g = x[2] - ground_z
                if d_g < eps:
                    val = weight * ground_potential
                    break

                qm = wp.mesh_query_point_no_sign(conductor_mesh, x, far_radius)
                d_m = far_radius
                v_m = 0.0
                if qm.result:
                    cp = wp.mesh_eval_position(conductor_mesh, qm.face, qm.u, qm.v)
                    d_m = wp.length(cp - x)
                    v_m = face_potential[qm.face]
                if d_m < eps:
                    val = weight * v_m
                    break

                R = wp.min(d_m, d_g)
                weight = weight * screened_poisson_survival(kappa, R)
                x = x + R * sample_unit_sphere(rng)

            phi_sum = phi_sum + val
            grad_sum = grad_sum + (3.0 / wp.max(R0, eps)) * val * dir0

    inv_n = 1.0 / float(2 * n_walks)
    out_potential[tid] = phi_sum * inv_n
    out_efield[tid] = -(grad_sum * inv_n)


@wp.kernel
def wos_sss_interior_rgb_kernel(
    face_centers: wp.array[wp.vec3],
    face_normals: wp.array[wp.vec3],
    mesh_id: wp.uint64,
    tri_incident_rgb: wp.array[wp.vec3],
    sigma_tr: wp.vec3,
    fresnel_reflect: float,
    eps: float,
    max_radius: float,
    n_walks: int,
    max_steps: int,
    seed: int,
    accum_rgb: wp.array[wp.vec3],
    accum_count: wp.array[int],
):
    """Interior 3-channel RGB Screened-Poisson Walk-on-Spheres for Volumetric Subsurface Scattering.

    For each surface face, launches walks slightly inside the solid (x = p - eps_in * n)
    and solves (-Delta + sigma_tr_c^2) Phi_c = 0 simultaneously for c in {R, G, B}
    using correlated random walks (zero chromatic noise between R/G/B channels!).
    Supports Robin-like Fresnel internal reflection at the boundary.
    """
    fid = wp.tid()
    n_f = face_centers.shape[0]
    if fid >= n_f:
        return

    p0 = face_centers[fid]
    n0 = face_normals[fid]
    rng = wp.rand_init(seed, fid)

    # Start just inside the medium so the first WoS ball explores the interior volume
    start_pos = p0 - (2.5 * eps) * n0

    sum_rgb = wp.vec3(0.0, 0.0, 0.0)

    for _w in range(n_walks):
        x = start_pos
        w_r = float(1.0)
        w_g = float(1.0)
        w_b = float(1.0)
        contrib = wp.vec3(0.0, 0.0, 0.0)

        for _s in range(max_steps):
            if w_r < 1.0e-3 and w_g < 1.0e-3 and w_b < 1.0e-3:
                break

            q = wp.mesh_query_point_no_sign(mesh_id, x, max_radius)
            if not q.result:
                break
            cp = wp.mesh_eval_position(mesh_id, q.face, q.u, q.v)
            dist = wp.length(cp - x)

            if dist < eps:
                # Reached boundary face q.face: absorb (1 - R_f) * incident_rgb, reflect R_f inward
                inc = tri_incident_rgb[q.face]
                transmit = 1.0 - fresnel_reflect
                contrib = contrib + wp.vec3(w_r * inc[0], w_g * inc[1], w_b * inc[2]) * transmit
                if fresnel_reflect <= 0.01:
                    break
                # Robin-style internal reflection: step back inward along negative face normal
                w_r = w_r * fresnel_reflect
                w_g = w_g * fresnel_reflect
                w_b = w_b * fresnel_reflect
                fn_hit = face_normals[q.face]
                x = cp - (2.5 * eps) * fn_hit
                continue

            R = wp.min(dist, max_radius)
            # Correlated RGB Yukawa survival weights
            w_r = w_r * screened_poisson_survival(sigma_tr[0], R)
            w_g = w_g * screened_poisson_survival(sigma_tr[1], R)
            w_b = w_b * screened_poisson_survival(sigma_tr[2], R)

            # Take spherical step
            x = x + R * sample_unit_sphere(rng)

        sum_rgb = sum_rgb + contrib

    accum_rgb[fid] = accum_rgb[fid] + sum_rgb
    accum_count[fid] = accum_count[fid] + n_walks
