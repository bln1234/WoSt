# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Walkin' Robin GPU Solver in NVIDIA Warp (Miller et al., SIGGRAPH 2024).

Implements:
- Section 4 & Algorithm 1: Walk on Stars with Dirichlet, Neumann, and Robin boundary conditions
  (with reflectance-bounded star radii, epsilon clamping, and Russian roulette termination)
- Section 6.1: Boundary Value Caching (BVC) for smooth, low-variance interior evaluation
- Section 6.2 & Appendix C: Reverse Random Walks (Reverse WoSt) with splatting
"""

from __future__ import annotations

import numpy as np
import warp as wp

wp.set_module_options({"enable_backward": False})

from .snch import INF_F, RobinSNCH, sample_triangle_cdf, star_radius_snch

PI = 3.141592653589793
INV_4PI = 0.07957747154594767


@wp.func
def unit_sphere_from_uv(u1: float, u2: float) -> wp.vec3:
    z = 1.0 - 2.0 * u1
    r = wp.sqrt(wp.max(0.0, 1.0 - z * z))
    phi = 2.0 * PI * u2
    return wp.vec3(r * wp.cos(phi), r * wp.sin(phi), z)


@wp.func
def greens_ball_3d(r: float, R: float) -> float:
    return INV_4PI * (1.0 / wp.max(r, 1.0e-9) - 1.0 / wp.max(R, 1.0e-9))


@wp.func
def greens_free_3d(r: float) -> float:
    return INV_4PI / wp.max(r, 1.0e-7)


@wp.func
def poisson_free_3d(x: wp.vec3, z: wp.vec3, nz: wp.vec3) -> float:
    d = z - x
    r = wp.length(d)
    if r < 1.0e-7:
        return 0.0
    return wp.dot(d, nz) * INV_4PI / (r * r * r)


@wp.func
def eval_volumetric_source(
    y: wp.vec3,
    uniform_source: float,
    source_box_min: wp.vec3,
    source_box_max: wp.vec3,
    source_box_val: float,
) -> float:
    val = uniform_source
    if (
        source_box_val != 0.0
        and y[0] >= source_box_min[0]
        and y[0] <= source_box_max[0]
        and y[1] >= source_box_min[1]
        and y[1] <= source_box_max[1]
        and y[2] >= source_box_min[2]
        and y[2] <= source_box_max[2]
    ):
        val = val + source_box_val
    return val


@wp.kernel
def wost_robin_kernel(
    query_points: wp.array(dtype=wp.vec3),
    query_normals: wp.array(dtype=wp.vec3),
    query_on_boundary: wp.array(dtype=int),
    # Geometry & SNCH
    full_mesh_id: wp.uint64,
    dirichlet_mesh_id: wp.uint64,
    has_dirichlet: int,
    verts: wp.array(dtype=wp.vec3),
    tris: wp.array(dtype=wp.vec3i),
    tri_normals: wp.array(dtype=wp.vec3),
    tri_mu: wp.array(dtype=float),
    tri_dirichlet: wp.array(dtype=int),
    tri_h: wp.array(dtype=float),
    tri_g: wp.array(dtype=float),
    adj_normals: wp.array(dtype=wp.vec3),
    adj_valid: wp.array(dtype=int),
    node_bmin: wp.array(dtype=wp.vec3),
    node_bmax: wp.array(dtype=wp.vec3),
    node_cone_axis: wp.array(dtype=wp.vec3),
    node_cone_angle: wp.array(dtype=float),
    node_mu_min: wp.array(dtype=float),
    node_mu_max: wp.array(dtype=float),
    node_has_dirichlet: wp.array(dtype=int),
    node_left: wp.array(dtype=int),
    node_right: wp.array(dtype=int),
    node_tri_start: wp.array(dtype=int),
    node_tri_count: wp.array(dtype=int),
    ordered_tris: wp.array(dtype=int),
    # Volumetric source
    uniform_source: float,
    source_box_min: wp.vec3,
    source_box_max: wp.vec3,
    source_box_val: float,
    # Solver parameters
    eps: float,
    max_radius: float,
    n_walks: int,
    max_steps: int,
    use_russian_roulette: int,
    seed: int,
    # Outputs (accumulated across parallel walks via atomic_add)
    out_sum: wp.array(dtype=float),
    out_sum2: wp.array(dtype=float),
    out_steps: wp.array(dtype=float),
):
    gid = wp.tid()
    n_q = query_points.shape[0]
    total_threads = n_q * n_walks
    if gid >= total_threads:
        return

    tid = gid // n_walks
    w = gid - tid * n_walks

    x = query_points[tid]
    nx = query_normals[tid]
    on_robin = query_on_boundary[tid]
    rng = wp.rand_init(seed, gid)

    throughput = float(1.0)
    est = float(0.0)
    walk_steps = int(0)

    for step in range(max_steps):
        walk_steps = walk_steps + 1

        # Line 1-2: Distance to absorbing Dirichlet boundary
        d_dir = max_radius
        if has_dirichlet != 0:
            q_dir = wp.mesh_query_point_no_sign(dirichlet_mesh_id, x, INF_F)
            if q_dir.result:
                cp = wp.mesh_eval_position(dirichlet_mesh_id, q_dir.face, q_dir.u, q_dir.v)
                d_dir = wp.length(cp - x)
                if d_dir < eps:
                    est = est + throughput * tri_g[q_dir.face]
                    break

        # Line 3-4: Star-shaped region radius via SNCH + epsilon clamp
        R = star_radius_snch(
            x,
            d_dir,
            verts,
            tris,
            tri_normals,
            tri_mu,
            tri_dirichlet,
            adj_normals,
            adj_valid,
            node_bmin,
            node_bmax,
            node_cone_axis,
            node_cone_angle,
            node_mu_min,
            node_mu_max,
            node_has_dirichlet,
            node_left,
            node_right,
            node_tri_start,
            node_tri_count,
            ordered_tris,
        )
        R = wp.clamp(R, eps, d_dir)

        # Line 5-6: Sample direction on sphere (interior) or inward hemisphere (on boundary)
        u_sph1 = wp.randf(rng)
        u_sph2 = wp.randf(rng)
        v = unit_sphere_from_uv(u_sph1, u_sph2)
        if on_robin != 0 and wp.dot(nx, v) > 0.0:
            v = -v

        # Line 7-8: Intersect reflecting boundary inside star region
        ray_eps = wp.min(1.0e-5 * R, 0.05 * eps)
        ray_start = x + v * ray_eps
        ray_len = wp.max(R - ray_eps, 1.0e-7)
        q_ray = wp.mesh_query_ray(full_mesh_id, ray_start, v, ray_len)

        hit_robin = False
        hit_dir = False
        hit_dist = R
        p = x + v * R
        np_next = wp.vec3(0.0, 0.0, 0.0)
        hit_face = int(-1)

        if q_ray.result:
            hit_face = q_ray.face
            hit_dist = q_ray.t + ray_eps
            p = x + v * hit_dist
            np_next = tri_normals[hit_face]
            if tri_dirichlet[hit_face] != 0:
                hit_dir = True
            else:
                hit_robin = True

        # Line 10: Volumetric source contribution I_f (uniform ball sample along ray)
        if uniform_source != 0.0 or source_box_val != 0.0:
            u_r = wp.randf(rng)
            r_y = R * wp.pow(wp.max(u_r, 1.0e-9), 1.0 / 3.0)
            if r_y < hit_dist:
                y = x + v * r_y
                f_val = eval_volumetric_source(
                    y, uniform_source, source_box_min, source_box_max, source_box_val
                )
                if f_val != 0.0:
                    i_f = (R * R * R / 3.0) * (1.0 / wp.max(r_y, 1.0e-9) - 1.0 / R) * f_val
                    est = est + throughput * i_f

        if hit_dir:
            est = est + throughput * tri_g[hit_face]
            break

        if hit_robin:
            # Line 9 & 11: Compute G^B / P^B and reflectance rho_mu in [0, 1]
            cos_theta = wp.abs(wp.dot(np_next, v))
            cos_safe = wp.max(cos_theta, 1.0e-5)
            g_over_p = (hit_dist / cos_safe) * wp.max(0.0, 1.0 - hit_dist / R)
            mu_p = tri_mu[hit_face]
            h_p = tri_h[hit_face]

            if mu_p > 1.0e-12:
                mu_gp = wp.clamp(mu_p * g_over_p, 0.0, 1.0)
                rho_mu = 1.0 - mu_gp
                if use_russian_roulette != 0:
                    # Zero-variance absorption estimator: absorb with prob (1 - rho_mu) yielding -h_p / mu_p
                    if rho_mu < wp.randf(rng):
                        est = est + throughput * (-h_p / mu_p)
                        break
                else:
                    est = est + throughput * (mu_gp * (-h_p / mu_p))
                    throughput = throughput * rho_mu
                    if throughput < 1.0e-5:
                        break
            else:
                # Pure Neumann: rho_mu = 1
                est = est - throughput * (g_over_p * h_p)

            x = p
            nx = np_next
            on_robin = 1
        else:
            x = p
            nx = wp.vec3(0.0, 0.0, 0.0)
            on_robin = 0

    wp.atomic_add(out_sum, tid, est)
    wp.atomic_add(out_sum2, tid, est * est)
    wp.atomic_add(out_steps, tid, float(walk_steps))


@wp.kernel
def wost_robin_wavefront_step_kernel(
    # Compact list of visible pixel indices
    vis_pixels: wp.array(dtype=int),
    gbuf_pos: wp.array(dtype=wp.vec3),
    gbuf_normal: wp.array(dtype=wp.vec3),
    gbuf_face: wp.array(dtype=int),
    # Persistent per-path wavefront state (length = n_vis * paths_per_pixel)
    wf_x: wp.array(dtype=wp.vec3),
    wf_nx: wp.array(dtype=wp.vec3),
    wf_on_robin: wp.array(dtype=int),
    wf_est: wp.array(dtype=float),
    wf_steps: wp.array(dtype=int),
    wf_rng: wp.array(dtype=wp.uint32),
    # Single Global SNCH
    full_mesh_id: wp.uint64,
    dirichlet_mesh_id: wp.uint64,
    has_dirichlet: int,
    verts: wp.array(dtype=wp.vec3),
    tris: wp.array(dtype=wp.vec3i),
    tri_normals: wp.array(dtype=wp.vec3),
    tri_mu: wp.array(dtype=float),
    tri_dirichlet: wp.array(dtype=int),
    tri_h: wp.array(dtype=float),
    tri_g: wp.array(dtype=float),
    tri_source: wp.array(dtype=float),
    adj_normals: wp.array(dtype=wp.vec3),
    adj_valid: wp.array(dtype=int),
    node_bmin: wp.array(dtype=wp.vec3),
    node_bmax: wp.array(dtype=wp.vec3),
    node_cone_axis: wp.array(dtype=wp.vec3),
    node_cone_angle: wp.array(dtype=float),
    node_mu_min: wp.array(dtype=float),
    node_mu_max: wp.array(dtype=float),
    node_has_dirichlet: wp.array(dtype=int),
    node_left: wp.array(dtype=int),
    node_right: wp.array(dtype=int),
    node_tri_start: wp.array(dtype=int),
    node_tri_count: wp.array(dtype=int),
    ordered_tris: wp.array(dtype=int),
    # Parameters
    eps: float,
    max_radius: float,
    paths_per_pixel: int,
    steps_per_frame: int,
    max_total_steps: int,
    # GPU-resident progressive accumulation buffers
    accum_temp_sum: wp.array(dtype=float),
    accum_sample_count: wp.array(dtype=int),
):
    """GPU Wavefront Robin WoSt (Paper Sec. 8): advances each visible-pixel path by steps_per_frame
    and respawns immediately on absorption for high-FPS, unbiased progressive convergence."""
    gid = wp.tid()
    n_vis = vis_pixels.shape[0]
    if gid >= n_vis * paths_per_pixel:
        return

    pix = vis_pixels[gid // paths_per_pixel]
    face0 = gbuf_face[pix]
    if face0 < 0:
        return

    if tri_dirichlet[face0] != 0:
        wp.atomic_add(accum_temp_sum, pix, tri_g[face0])
        wp.atomic_add(accum_sample_count, pix, 1)
        return

    x = wf_x[gid]
    nx = wf_nx[gid]
    on_robin = wf_on_robin[gid]
    est = wf_est[gid]
    total_steps = wf_steps[gid]
    rng = wf_rng[gid]
    src_val = tri_source[face0]

    for _ in range(steps_per_frame):
        # Respawn if starting fresh
        if total_steps == 0:
            x = gbuf_pos[pix]
            nx = gbuf_normal[pix]
            on_robin = int(1)
            est = float(0.0)

        total_steps = total_steps + 1
        terminated = False

        d_dir = max_radius
        if has_dirichlet != 0:
            q_dir = wp.mesh_query_point_no_sign(dirichlet_mesh_id, x, INF_F)
            if q_dir.result:
                cp = wp.mesh_eval_position(dirichlet_mesh_id, q_dir.face, q_dir.u, q_dir.v)
                d_dir = wp.length(cp - x)
                if d_dir < eps:
                    est = est + tri_g[q_dir.face]
                    terminated = True

        if not terminated:
            R = star_radius_snch(
                x,
                d_dir,
                verts,
                tris,
                tri_normals,
                tri_mu,
                tri_dirichlet,
                adj_normals,
                adj_valid,
                node_bmin,
                node_bmax,
                node_cone_axis,
                node_cone_angle,
                node_mu_min,
                node_mu_max,
                node_has_dirichlet,
                node_left,
                node_right,
                node_tri_start,
                node_tri_count,
                ordered_tris,
            )
            R = wp.clamp(R, eps, d_dir)

            u_sph1 = wp.randf(rng)
            u_sph2 = wp.randf(rng)
            v = unit_sphere_from_uv(u_sph1, u_sph2)
            if on_robin != 0 and wp.dot(nx, v) > 0.0:
                v = -v

            ray_eps = wp.min(1.0e-5 * R, 0.05 * eps)
            ray_start = x + v * ray_eps
            ray_len = wp.max(R - ray_eps, 1.0e-7)
            q_ray = wp.mesh_query_ray(full_mesh_id, ray_start, v, ray_len)

            hit_robin = False
            hit_dir = False
            hit_dist = R
            p = x + v * R
            np_next = wp.vec3(0.0, 0.0, 0.0)
            hit_face = int(-1)

            if q_ray.result:
                hit_face = q_ray.face
                hit_dist = q_ray.t + ray_eps
                p = x + v * hit_dist
                np_next = tri_normals[hit_face]
                if tri_dirichlet[hit_face] != 0:
                    hit_dir = True
                else:
                    hit_robin = True

            if src_val != 0.0:
                u_r = wp.randf(rng)
                r_y = R * wp.pow(wp.max(u_r, 1.0e-4), 1.0 / 3.0)
                if r_y < hit_dist:
                    est = est + (R * R * R / 3.0) * (1.0 / wp.max(r_y, 0.02 * R) - 1.0 / R) * src_val

            if hit_dir:
                est = est + tri_g[hit_face]
                terminated = True
            elif hit_robin:
                cos_theta = wp.abs(wp.dot(np_next, v))
                cos_safe = wp.max(cos_theta, 1.0e-5)
                g_over_p = (hit_dist / cos_safe) * wp.max(0.0, 1.0 - hit_dist / R)
                mu_p = tri_mu[hit_face]
                h_p = tri_h[hit_face]

                if mu_p > 1.0e-12:
                    mu_gp = wp.clamp(mu_p * g_over_p, 0.0, 1.0)
                    rho_mu = 1.0 - mu_gp
                    if rho_mu < wp.randf(rng) or total_steps >= max_total_steps:
                        est = est + (-h_p / mu_p)
                        terminated = True
                else:
                    est = est - (g_over_p * h_p)
                    if total_steps >= max_total_steps:
                        terminated = True

                if not terminated:
                    x = p
                    nx = np_next
                    on_robin = 1
            else:
                if total_steps >= max_total_steps:
                    terminated = True
                else:
                    x = p
                    nx = wp.vec3(0.0, 0.0, 0.0)
                    on_robin = 0

        if terminated:
            wp.atomic_add(accum_temp_sum, pix, est)
            wp.atomic_add(accum_sample_count, pix, 1)
            total_steps = int(0)

    wf_x[gid] = x
    wf_nx[gid] = nx
    wf_on_robin[gid] = on_robin
    wf_est[gid] = est
    wf_steps[gid] = total_steps
    wf_rng[gid] = rng


@wp.kernel
def wost_robin_deferred_kernel(
    # GPU-resident G-Buffer
    gbuf_pos: wp.array(dtype=wp.vec3),
    gbuf_normal: wp.array(dtype=wp.vec3),
    gbuf_face: wp.array(dtype=int),
    # Single Global SNCH
    full_mesh_id: wp.uint64,
    dirichlet_mesh_id: wp.uint64,
    has_dirichlet: int,
    verts: wp.array(dtype=wp.vec3),
    tris: wp.array(dtype=wp.vec3i),
    tri_normals: wp.array(dtype=wp.vec3),
    tri_mu: wp.array(dtype=float),
    tri_dirichlet: wp.array(dtype=int),
    tri_h: wp.array(dtype=float),
    tri_g: wp.array(dtype=float),
    tri_source: wp.array(dtype=float),
    adj_normals: wp.array(dtype=wp.vec3),
    adj_valid: wp.array(dtype=int),
    node_bmin: wp.array(dtype=wp.vec3),
    node_bmax: wp.array(dtype=wp.vec3),
    node_cone_axis: wp.array(dtype=wp.vec3),
    node_cone_angle: wp.array(dtype=float),
    node_mu_min: wp.array(dtype=float),
    node_mu_max: wp.array(dtype=float),
    node_has_dirichlet: wp.array(dtype=int),
    node_left: wp.array(dtype=int),
    node_right: wp.array(dtype=int),
    node_tri_start: wp.array(dtype=int),
    node_tri_count: wp.array(dtype=int),
    ordered_tris: wp.array(dtype=int),
    # Solver parameters
    eps: float,
    max_radius: float,
    walks_per_pixel: int,
    max_steps: int,
    seed: int,
    # GPU-resident progressive accumulation buffers
    accum_temp_sum: wp.array(dtype=float),
    accum_sample_count: wp.array(dtype=int),
):
    """Single-launch GPU deferred-shading Robin WoSt kernel over a global SNCH."""
    gid = wp.tid()
    n_pix = gbuf_face.shape[0]
    if gid >= n_pix * walks_per_pixel:
        return

    pix = gid // walks_per_pixel
    face0 = gbuf_face[pix]
    if face0 < 0:
        return

    # Fast path: pixel directly on a Dirichlet cold plate
    if tri_dirichlet[face0] != 0:
        wp.atomic_add(accum_temp_sum, pix, tri_g[face0])
        wp.atomic_add(accum_sample_count, pix, 1)
        return

    x = gbuf_pos[pix]
    nx = gbuf_normal[pix]
    on_robin = int(1)
    src_val = tri_source[face0]
    rng = wp.rand_init(seed, gid)

    est = float(0.0)
    for step in range(max_steps):
        d_dir = max_radius
        if has_dirichlet != 0:
            q_dir = wp.mesh_query_point_no_sign(dirichlet_mesh_id, x, INF_F)
            if q_dir.result:
                cp = wp.mesh_eval_position(dirichlet_mesh_id, q_dir.face, q_dir.u, q_dir.v)
                d_dir = wp.length(cp - x)
                if d_dir < eps:
                    est = est + tri_g[q_dir.face]
                    break

        R = star_radius_snch(
            x,
            d_dir,
            verts,
            tris,
            tri_normals,
            tri_mu,
            tri_dirichlet,
            adj_normals,
            adj_valid,
            node_bmin,
            node_bmax,
            node_cone_axis,
            node_cone_angle,
            node_mu_min,
            node_mu_max,
            node_has_dirichlet,
            node_left,
            node_right,
            node_tri_start,
            node_tri_count,
            ordered_tris,
        )
        R = wp.clamp(R, eps, d_dir)

        u_sph1 = wp.randf(rng)
        u_sph2 = wp.randf(rng)
        v = unit_sphere_from_uv(u_sph1, u_sph2)
        if on_robin != 0 and wp.dot(nx, v) > 0.0:
            v = -v

        ray_eps = wp.min(1.0e-5 * R, 0.05 * eps)
        ray_start = x + v * ray_eps
        ray_len = wp.max(R - ray_eps, 1.0e-7)
        q_ray = wp.mesh_query_ray(full_mesh_id, ray_start, v, ray_len)

        hit_robin = False
        hit_dir = False
        hit_dist = R
        p = x + v * R
        np_next = wp.vec3(0.0, 0.0, 0.0)
        hit_face = int(-1)

        if q_ray.result:
            hit_face = q_ray.face
            hit_dist = q_ray.t + ray_eps
            p = x + v * hit_dist
            np_next = tri_normals[hit_face]
            if tri_dirichlet[hit_face] != 0:
                hit_dir = True
            else:
                hit_robin = True

        if src_val != 0.0:
            u_r = wp.randf(rng)
            r_y = R * wp.pow(wp.max(u_r, 1.0e-9), 1.0 / 3.0)
            if r_y < hit_dist:
                est = est + (R * R * R / 3.0) * (1.0 / wp.max(r_y, 1.0e-9) - 1.0 / R) * src_val

        if hit_dir:
            est = est + tri_g[hit_face]
            break

        if hit_robin:
            cos_theta = wp.abs(wp.dot(np_next, v))
            cos_safe = wp.max(cos_theta, 1.0e-5)
            g_over_p = (hit_dist / cos_safe) * wp.max(0.0, 1.0 - hit_dist / R)
            mu_p = tri_mu[hit_face]
            h_p = tri_h[hit_face]

            if mu_p > 1.0e-12:
                mu_gp = wp.clamp(mu_p * g_over_p, 0.0, 1.0)
                rho_mu = 1.0 - mu_gp
                if rho_mu < wp.randf(rng):
                    est = est + (-h_p / mu_p)
                    break
            else:
                est = est - (g_over_p * h_p)

            x = p
            nx = np_next
            on_robin = 1
        else:
            x = p
            nx = wp.vec3(0.0, 0.0, 0.0)
            on_robin = 0

    wp.atomic_add(accum_temp_sum, pix, est)
    wp.atomic_add(accum_sample_count, pix, 1)


@wp.kernel
def bvc_evaluate_kernel(
    query_points: wp.array(dtype=wp.vec3),
    cache_points: wp.array(dtype=wp.vec3),
    cache_normals: wp.array(dtype=wp.vec3),
    cache_u: wp.array(dtype=float),
    cache_mu: wp.array(dtype=float),
    cache_h: wp.array(dtype=float),
    total_robin_area: float,
    out_u: wp.array(dtype=float),
):
    """Section 6.1 Equation (13): Evaluate interior solution from cached Robin boundary values."""
    tid = wp.tid()
    if tid >= query_points.shape[0]:
        return

    x = query_points[tid]
    n_cache = cache_points.shape[0]
    acc = float(0.0)

    for j in range(n_cache):
        z = cache_points[j]
        nz = cache_normals[j]
        r = wp.length(z - x)
        if r < 1.0e-5:
            continue
        g_free = greens_free_3d(r)
        p_free = poisson_free_3d(x, z, nz)
        u_z = cache_u[j]
        mu_z = cache_mu[j]
        h_z = cache_h[j]
        acc = acc + (p_free - mu_z * g_free) * u_z - g_free * h_z

    out_u[tid] = acc * (total_robin_area / float(wp.max(n_cache, 1)))


@wp.kernel
def reverse_wost_splat_kernel(
    n_reverse_walks: int,
    query_points: wp.array(dtype=wp.vec3),
    # Geometry & SNCH
    full_mesh_id: wp.uint64,
    dirichlet_mesh_id: wp.uint64,
    has_dirichlet: int,
    verts: wp.array(dtype=wp.vec3),
    tris: wp.array(dtype=wp.vec3i),
    tri_normals: wp.array(dtype=wp.vec3),
    tri_mu: wp.array(dtype=float),
    tri_dirichlet: wp.array(dtype=int),
    tri_h: wp.array(dtype=float),
    robin_cdf: wp.array(dtype=float),
    total_robin_area: float,
    adj_normals: wp.array(dtype=wp.vec3),
    adj_valid: wp.array(dtype=int),
    node_bmin: wp.array(dtype=wp.vec3),
    node_bmax: wp.array(dtype=wp.vec3),
    node_cone_axis: wp.array(dtype=wp.vec3),
    node_cone_angle: wp.array(dtype=float),
    node_mu_min: wp.array(dtype=float),
    node_mu_max: wp.array(dtype=float),
    node_has_dirichlet: wp.array(dtype=int),
    node_left: wp.array(dtype=int),
    node_right: wp.array(dtype=int),
    node_tri_start: wp.array(dtype=int),
    node_tri_count: wp.array(dtype=int),
    ordered_tris: wp.array(dtype=int),
    eps: float,
    max_steps: int,
    seed: int,
    out_accum: wp.array(dtype=float),
):
    """Section 6.2 & Appendix C (Eq. 39-40): Reverse WoSt walks splatting Robin h onto query points."""
    wid = wp.tid()
    if wid >= n_reverse_walks:
        return

    rng = wp.rand_init(seed, wid)
    u_tri = wp.randf(rng)
    f0 = sample_triangle_cdf(u_tri, robin_cdf)
    idx = tris[f0]
    a, b, c = verts[idx[0]], verts[idx[1]], verts[idx[2]]
    r1 = wp.sqrt(wp.randf(rng))
    r2 = wp.randf(rng)
    z = a * (1.0 - r1) + b * (r1 * (1.0 - r2)) + c * (r1 * r2)
    nz = tri_normals[f0]
    h0 = tri_h[f0]
    if wp.abs(h0) < 1.0e-12:
        return

    weight = (-h0 * total_robin_area) / float(n_reverse_walks)
    on_robin = int(1)
    n_queries = query_points.shape[0]

    for step in range(max_steps):
        d_dir = 4.0 * wp.length(node_bmax[0] - node_bmin[0])
        if has_dirichlet != 0:
            q_dir = wp.mesh_query_point_no_sign(dirichlet_mesh_id, z, INF_F)
            if q_dir.result:
                cp = wp.mesh_eval_position(dirichlet_mesh_id, q_dir.face, q_dir.u, q_dir.v)
                d_dir = wp.length(cp - z)
                if d_dir < eps:
                    break

        R = star_radius_snch(
            z,
            d_dir,
            verts,
            tris,
            tri_normals,
            tri_mu,
            tri_dirichlet,
            adj_normals,
            adj_valid,
            node_bmin,
            node_bmax,
            node_cone_axis,
            node_cone_angle,
            node_mu_min,
            node_mu_max,
            node_has_dirichlet,
            node_left,
            node_right,
            node_tri_start,
            node_tri_count,
            ordered_tris,
        )
        R = wp.max(eps, R)
        if has_dirichlet != 0:
            R = wp.max(eps, wp.min(R, d_dir))

        for q_i in range(n_queries):
            xq = query_points[q_i]
            d_vec = xq - z
            dist = wp.length(d_vec)
            if dist > 1.0e-6 and dist < R:
                dir_q = d_vec / dist
                if on_robin == 0 or wp.dot(nz, dir_q) <= 0.0:
                    q_vis = wp.mesh_query_ray(
                        full_mesh_id, z + dir_q * (1.0e-5 * R), dir_q, dist - 2.0e-5 * R
                    )
                    if not q_vis.result:
                        g_b = greens_ball_3d(dist, R)
                        alpha_factor = 2.0 if on_robin != 0 else 1.0
                        wp.atomic_add(out_accum, q_i, weight * alpha_factor * g_b)

        u_sph1 = wp.randf(rng)
        u_sph2 = wp.randf(rng)
        v = unit_sphere_from_uv(u_sph1, u_sph2)
        if on_robin != 0 and wp.dot(nz, v) > 0.0:
            v = -v
        q_ray = wp.mesh_query_ray(full_mesh_id, z + v * (1.0e-5 * R), v, R * (1.0 - 1.0e-5))
        if q_ray.result:
            hit_face = q_ray.face
            if tri_dirichlet[hit_face] != 0:
                break
            hit_dist = q_ray.t + 1.0e-5 * R
            p = z + v * hit_dist
            np_next = tri_normals[hit_face]
            cos_theta = wp.max(wp.abs(wp.dot(np_next, v)), 1.0e-5)
            g_over_p = (hit_dist / cos_theta) * wp.max(0.0, 1.0 - hit_dist / R)
            rho_mu = wp.clamp(1.0 - tri_mu[hit_face] * g_over_p, 0.0, 1.0)
            if rho_mu < wp.randf(rng):
                break
            z = p
            nz = np_next
            on_robin = 1
        else:
            z = z + v * R
            nz = wp.vec3(0.0, 0.0, 0.0)
            on_robin = 0


class RobinWoStSolver:
    """High-level wrapper for Algorithm 1 (Forward WoSt), Section 6.1 (BVC), and Section 6.2 (Reverse WoSt)."""

    def __init__(
        self,
        snch: RobinSNCH,
        tri_h: np.ndarray | float = 0.0,
        tri_g: np.ndarray | float = 0.0,
        uniform_source: float = 0.0,
        source_box: tuple[np.ndarray, np.ndarray, float] | None = None,
        epsilon: float | None = None,
    ):
        self.snch = snch
        self.device = snch.device
        n_tris = len(snch.triangles_np)

        if np.ndim(tri_h) == 0:
            self.tri_h_np = np.full(n_tris, float(tri_h), dtype=np.float32)
        else:
            self.tri_h_np = np.asarray(tri_h, dtype=np.float32)

        if np.ndim(tri_g) == 0:
            self.tri_g_np = np.full(n_tris, float(tri_g), dtype=np.float32)
        else:
            self.tri_g_np = np.asarray(tri_g, dtype=np.float32)

        self.tri_h = wp.array(self.tri_h_np, dtype=float, device=self.device)
        self.tri_g = wp.array(self.tri_g_np, dtype=float, device=self.device)
        self.tri_source_np = np.zeros(n_tris, dtype=np.float32)
        self.tri_source = wp.zeros(n_tris, dtype=float, device=self.device)

        self.uniform_source = float(uniform_source)
        if source_box is not None:
            self.source_box_min = wp.vec3(*[float(v) for v in source_box[0]])
            self.source_box_max = wp.vec3(*[float(v) for v in source_box[1]])
            self.source_box_val = float(source_box[2])
        else:
            self.source_box_min = wp.vec3(0.0, 0.0, 0.0)
            self.source_box_max = wp.vec3(0.0, 0.0, 0.0)
            self.source_box_val = 0.0

        self.epsilon = float(epsilon) if epsilon is not None else 0.001 * snch.bbox_diag

    def update_boundary_data(self, tri_h: np.ndarray, tri_g: np.ndarray | None = None) -> None:
        self.tri_h_np = np.asarray(tri_h, dtype=np.float32)
        self.tri_h = wp.array(self.tri_h_np, dtype=float, device=self.device)
        if tri_g is not None:
            self.tri_g_np = np.asarray(tri_g, dtype=np.float32)
            self.tri_g = wp.array(self.tri_g_np, dtype=float, device=self.device)

    def set_per_triangle_source(self, tri_source: np.ndarray) -> None:
        self.tri_source_np = np.asarray(tri_source, dtype=np.float32)
        self.tri_source = wp.array(self.tri_source_np, dtype=float, device=self.device)

    def create_wavefront_state(self, n_visible: int, paths_per_pixel: int = 2, seed: int = 42) -> dict[str, wp.array]:
        n_paths = max(int(n_visible) * int(paths_per_pixel), 1)
        rng_seeds = (
            np.arange(n_paths, dtype=np.uint32) * np.uint32(747796405)
            + np.uint32((int(seed) * 2891336453 + 1) & 0xFFFFFFFF)
        )
        return {
            "x": wp.zeros(n_paths, dtype=wp.vec3, device=self.device),
            "nx": wp.zeros(n_paths, dtype=wp.vec3, device=self.device),
            "on_robin": wp.zeros(n_paths, dtype=int, device=self.device),
            "est": wp.zeros(n_paths, dtype=float, device=self.device),
            "steps": wp.zeros(n_paths, dtype=int, device=self.device),
            "rng": wp.array(rng_seeds, dtype=wp.uint32, device=self.device),
        }

    def step_wavefront_gpu(
        self,
        vis_pixels: wp.array,
        gbuf_pos: wp.array,
        gbuf_normal: wp.array,
        gbuf_face: wp.array,
        wf_state: dict[str, wp.array],
        accum_temp_sum: wp.array,
        accum_sample_count: wp.array,
        paths_per_pixel: int = 2,
        steps_per_frame: int = 4,
        max_total_steps: int = 512,
    ) -> None:
        """Single wp.launch GPU Wavefront step over compact visible pixels."""
        n_vis = vis_pixels.shape[0]
        if n_vis == 0:
            return
        s = self.snch
        wp.launch(
            wost_robin_wavefront_step_kernel,
            dim=n_vis * int(paths_per_pixel),
            inputs=[
                vis_pixels,
                gbuf_pos,
                gbuf_normal,
                gbuf_face,
                wf_state["x"],
                wf_state["nx"],
                wf_state["on_robin"],
                wf_state["est"],
                wf_state["steps"],
                wf_state["rng"],
                s.full_mesh.id,
                s.dirichlet_mesh.id,
                int(s.has_dirichlet),
                s.verts,
                s.tris,
                s.tri_normals,
                s.tri_mu,
                s.tri_dirichlet,
                self.tri_h,
                self.tri_g,
                self.tri_source,
                s.adj_normals,
                s.adj_valid,
                s.node_bmin,
                s.node_bmax,
                s.node_cone_axis,
                s.node_cone_angle,
                s.node_mu_min,
                s.node_mu_max,
                s.node_has_dirichlet,
                s.node_left,
                s.node_right,
                s.node_tri_start,
                s.node_tri_count,
                s.ordered_tris,
                self.epsilon,
                float(max(4.0 * s.bbox_diag, 1.0)),
                int(paths_per_pixel),
                int(steps_per_frame),
                int(max_total_steps),
            ],
            outputs=[accum_temp_sum, accum_sample_count],
            device=self.device,
        )

    def solve_deferred_gpu(
        self,
        gbuf_pos: wp.array,
        gbuf_normal: wp.array,
        gbuf_face: wp.array,
        accum_temp_sum: wp.array,
        accum_sample_count: wp.array,
        walks_per_pixel: int = 2,
        max_steps: int = 128,
        seed: int = 42,
    ) -> None:
        """Single wp.launch progressive solve directly into GPU accumulation buffers."""
        s = self.snch
        n_pix = gbuf_face.shape[0]
        wp.launch(
            wost_robin_deferred_kernel,
            dim=n_pix * int(walks_per_pixel),
            inputs=[
                gbuf_pos,
                gbuf_normal,
                gbuf_face,
                s.full_mesh.id,
                s.dirichlet_mesh.id,
                int(s.has_dirichlet),
                s.verts,
                s.tris,
                s.tri_normals,
                s.tri_mu,
                s.tri_dirichlet,
                self.tri_h,
                self.tri_g,
                self.tri_source,
                s.adj_normals,
                s.adj_valid,
                s.node_bmin,
                s.node_bmax,
                s.node_cone_axis,
                s.node_cone_angle,
                s.node_mu_min,
                s.node_mu_max,
                s.node_has_dirichlet,
                s.node_left,
                s.node_right,
                s.node_tri_start,
                s.node_tri_count,
                s.ordered_tris,
                self.epsilon,
                float(max(4.0 * s.bbox_diag, 1.0)),
                int(walks_per_pixel),
                int(max_steps),
                int(seed),
            ],
            outputs=[accum_temp_sum, accum_sample_count],
            device=self.device,
        )

    def solve(
        self,
        points: np.ndarray,
        normals: np.ndarray | None = None,
        on_boundary: np.ndarray | None = None,
        n_walks: int = 64,
        max_steps: int = 1024,
        use_russian_roulette: bool = True,
        seed: int = 42,
    ) -> dict[str, np.ndarray]:
        pts = np.asarray(points, dtype=np.float32)
        n_q = len(pts)
        if n_q == 0:
            return {"mean": np.zeros(0), "stderr": np.zeros(0), "avg_steps": np.zeros(0)}
        nms = np.zeros((n_q, 3), dtype=np.float32) if normals is None else np.asarray(normals, dtype=np.float32)
        on_b = np.zeros(n_q, dtype=np.int32) if on_boundary is None else np.asarray(on_boundary, dtype=np.int32)

        q_pts = wp.array(pts, dtype=wp.vec3, device=self.device)
        q_nms = wp.array(nms, dtype=wp.vec3, device=self.device)
        q_onb = wp.array(on_b, dtype=int, device=self.device)
        out_sum = wp.zeros(n_q, dtype=float, device=self.device)
        out_sum2 = wp.zeros(n_q, dtype=float, device=self.device)
        out_steps = wp.zeros(n_q, dtype=float, device=self.device)

        s = self.snch
        wp.launch(
            wost_robin_kernel,
            dim=n_q * int(n_walks),
            inputs=[
                q_pts,
                q_nms,
                q_onb,
                s.full_mesh.id,
                s.dirichlet_mesh.id,
                int(s.has_dirichlet),
                s.verts,
                s.tris,
                s.tri_normals,
                s.tri_mu,
                s.tri_dirichlet,
                self.tri_h,
                self.tri_g,
                s.adj_normals,
                s.adj_valid,
                s.node_bmin,
                s.node_bmax,
                s.node_cone_axis,
                s.node_cone_angle,
                s.node_mu_min,
                s.node_mu_max,
                s.node_has_dirichlet,
                s.node_left,
                s.node_right,
                s.node_tri_start,
                s.node_tri_count,
                s.ordered_tris,
                self.uniform_source,
                self.source_box_min,
                self.source_box_max,
                self.source_box_val,
                self.epsilon,
                float(max(4.0 * s.bbox_diag, 1.0)),
                int(n_walks),
                int(max_steps),
                int(use_russian_roulette),
                int(seed),
            ],
            outputs=[out_sum, out_sum2, out_steps],
            device=self.device,
        )
        wp.synchronize_device(self.device)
        mean_np = out_sum.numpy() / float(max(n_walks, 1))
        var_np = np.maximum(out_sum2.numpy() / float(max(n_walks, 1)) - mean_np * mean_np, 0.0)
        stderr_np = np.sqrt(var_np / float(max(n_walks, 1)))
        steps_np = out_steps.numpy() / float(max(n_walks, 1))
        return {"mean": mean_np, "stderr": stderr_np, "avg_steps": steps_np}

    def solve_bvc(
        self,
        interior_points: np.ndarray,
        n_cache_points: int = 1024,
        walks_per_cache: int = 128,
        max_steps: int = 1024,
        seed: int = 123,
    ) -> dict[str, np.ndarray]:
        """Section 6.1 Boundary Value Caching (BVC) for pure Robin domains."""
        rng = np.random.default_rng(seed)
        s = self.snch
        u_tri = rng.random(n_cache_points)
        tri_ids = np.clip(np.searchsorted(s.robin_cdf_np, u_tri), 0, len(s.triangles_np) - 1)

        r1 = np.sqrt(rng.random(n_cache_points)).astype(np.float32)
        r2 = rng.random(n_cache_points).astype(np.float32)
        v0 = s.vertices_np[s.triangles_np[tri_ids, 0]]
        v1 = s.vertices_np[s.triangles_np[tri_ids, 1]]
        v2 = s.vertices_np[s.triangles_np[tri_ids, 2]]
        c_pts = v0 * (1.0 - r1)[:, None] + v1 * (r1 * (1.0 - r2))[:, None] + v2 * (r1 * r2)[:, None]
        c_nms = s.normals_np[tri_ids]
        c_mu = s.mu_np[tri_ids]
        c_h = self.tri_h_np[tri_ids]

        cache_res = self.solve(
            c_pts,
            normals=c_nms,
            on_boundary=np.ones(n_cache_points, dtype=np.int32),
            n_walks=walks_per_cache,
            max_steps=max_steps,
            use_russian_roulette=True,
            seed=seed + 17,
        )

        q_pts = wp.array(np.asarray(interior_points, dtype=np.float32), dtype=wp.vec3, device=self.device)
        out_u = wp.zeros(len(interior_points), dtype=float, device=self.device)
        wp.launch(
            bvc_evaluate_kernel,
            dim=len(interior_points),
            inputs=[
                q_pts,
                wp.array(c_pts, dtype=wp.vec3, device=self.device),
                wp.array(c_nms, dtype=wp.vec3, device=self.device),
                wp.array(cache_res["mean"].astype(np.float32), dtype=float, device=self.device),
                wp.array(c_mu, dtype=float, device=self.device),
                wp.array(c_h, dtype=float, device=self.device),
                float(s.total_robin_area),
            ],
            outputs=[out_u],
            device=self.device,
        )
        wp.synchronize_device(self.device)
        return {"mean": out_u.numpy(), "cache_mean": cache_res["mean"], "cache_points": c_pts}

    def solve_reverse(
        self,
        interior_points: np.ndarray,
        n_reverse_walks: int = 8192,
        max_steps: int = 512,
        seed: int = 777,
    ) -> np.ndarray:
        """Section 6.2 & Appendix C Reverse WoSt splatting."""
        q_pts = wp.array(np.asarray(interior_points, dtype=np.float32), dtype=wp.vec3, device=self.device)
        out_accum = wp.zeros(len(interior_points), dtype=float, device=self.device)
        s = self.snch
        wp.launch(
            reverse_wost_splat_kernel,
            dim=n_reverse_walks,
            inputs=[
                int(n_reverse_walks),
                q_pts,
                s.full_mesh.id,
                s.dirichlet_mesh.id,
                int(s.has_dirichlet),
                s.verts,
                s.tris,
                s.tri_normals,
                s.tri_mu,
                s.tri_dirichlet,
                self.tri_h,
                s.robin_cdf,
                float(s.total_robin_area),
                s.adj_normals,
                s.adj_valid,
                s.node_bmin,
                s.node_bmax,
                s.node_cone_axis,
                s.node_cone_angle,
                s.node_mu_min,
                s.node_mu_max,
                s.node_has_dirichlet,
                s.node_left,
                s.node_right,
                s.node_tri_start,
                s.node_tri_count,
                s.ordered_tris,
                self.epsilon,
                int(max_steps),
                int(seed),
            ],
            outputs=[out_accum],
            device=self.device,
        )
        wp.synchronize_device(self.device)
        return out_accum.numpy()
