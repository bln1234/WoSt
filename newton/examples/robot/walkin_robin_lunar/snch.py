# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Spatialized Normal Cone Hierarchy (SNCH) for Robin Walk on Stars (Section 5, Algorithms 2-4).

Implements:
- SAH-based binary SNCH construction with AABB, normal cone (axis, half_angle), and [mu_min, mu_max]
- Per-edge adjacent triangle normal precomputation for exact silhouette edge detection
- GPU Warp functions strictly following Miller et al. [SIGGRAPH 2024] Algorithms 2, 3, and 4
- Triangle area CDF for importance sampling Robin boundary data h (Query 4)
"""

from __future__ import annotations

import numpy as np
import warp as wp

wp.set_module_options({"enable_backward": False})

INF_F = 1.0e30
EPS_F = 1.0e-7


@wp.func
def closest_point_segment(p: wp.vec3, a: wp.vec3, b: wp.vec3) -> wp.vec3:
    ab = b - a
    denom = wp.dot(ab, ab)
    if denom < 1.0e-14:
        return a
    t = wp.clamp(wp.dot(p - a, ab) / denom, 0.0, 1.0)
    return a + ab * t


@wp.func
def closest_point_triangle(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3) -> wp.vec3:
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return a

    bp = p - b
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return b

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / wp.max(d1 - d3, 1.0e-14)
        return a + ab * v

    cp = p - c
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return c

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / wp.max(d2 - d6, 1.0e-14)
        return a + ac * w

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / wp.max((d4 - d3) + (d5 - d6), 1.0e-14)
        return b + (c - b) * w

    denom = 1.0 / wp.max(va + vb + vc, 1.0e-14)
    v = vb * denom
    w = vc * denom
    return a + ab * v + ac * w


@wp.func
def farthest_point_triangle(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3) -> wp.vec3:
    da = wp.dot(a - p, a - p)
    db = wp.dot(b - p, b - p)
    dc = wp.dot(c - p, c - p)
    if da >= db and da >= dc:
        return a
    if db >= dc:
        return b
    return c


@wp.func
def aabb_min_max_dist(p: wp.vec3, bmin: wp.vec3, bmax: wp.vec3) -> wp.vec2:
    # Closest point on AABB to p
    cx = wp.clamp(p[0], bmin[0], bmax[0])
    cy = wp.clamp(p[1], bmin[1], bmax[1])
    cz = wp.clamp(p[2], bmin[2], bmax[2])
    dmin = wp.length(wp.vec3(cx, cy, cz) - p)

    # Farthest corner of AABB from p
    fx = bmax[0] if (p[0] - bmin[0]) < (bmax[0] - p[0]) else bmin[0]
    fy = bmax[1] if (p[1] - bmin[1]) < (bmax[1] - p[1]) else bmin[1]
    fz = bmax[2] if (p[2] - bmin[2]) < (bmax[2] - p[2]) else bmin[2]
    dmax = wp.length(wp.vec3(fx, fy, fz) - p)
    return wp.vec2(dmin, dmax)


@wp.func
def view_cone_for_aabb(p: wp.vec3, bmin: wp.vec3, bmax: wp.vec3) -> wp.vec4:
    """Returns (axis_x, axis_y, axis_z, half_angle) of a bounding view cone from p to AABB."""
    center = 0.5 * (bmin + bmax)
    ext = 0.5 * (bmax - bmin)
    to_c = center - p
    dist_c = wp.length(to_c)
    radius = wp.length(ext)
    if dist_c <= radius + 1.0e-7:
        return wp.vec4(0.0, 0.0, 1.0, 3.14159265)
    axis = to_c / dist_c
    sin_a = wp.clamp(radius / dist_c, 0.0, 1.0)
    half_angle = wp.asin(sin_a)
    return wp.vec4(axis[0], axis[1], axis[2], half_angle)


@wp.func
def check_silhouette_and_cos_bounds(
    p: wp.vec3,
    bmin: wp.vec3,
    bmax: wp.vec3,
    cone_axis: wp.vec3,
    cone_half_angle: float,
) -> wp.vec3:
    """Algorithm 4 line 4: HasSilhouette + [|cos_min|, |cos_max|].
    Returns vec3(has_silhouette (1.0 or 0.0), cos_min, cos_max).
    """
    half_pi = 1.57079633
    if cone_half_angle >= half_pi - 1.0e-5:
        return wp.vec3(1.0, 0.0, 1.0)

    vc = view_cone_for_aabb(p, bmin, bmax)
    vc_angle = vc[3]
    if vc_angle >= half_pi - 1.0e-5:
        return wp.vec3(1.0, 0.0, 1.0)

    vc_axis = wp.vec3(vc[0], vc[1], vc[2])
    dot_axes = wp.clamp(wp.dot(vc_axis, cone_axis), -1.0, 1.0)
    theta_axes = wp.acos(dot_axes)
    spread = cone_half_angle + vc_angle

    theta_min = wp.max(0.0, theta_axes - spread)
    theta_max = wp.min(3.14159265, theta_axes + spread)

    # A silhouette can exist iff the angle interval crosses pi/2
    if theta_min <= half_pi and theta_max >= half_pi:
        return wp.vec3(1.0, 0.0, 1.0)

    c1 = wp.abs(wp.cos(theta_min))
    c2 = wp.abs(wp.cos(theta_max))
    cos_min = wp.min(c1, c2)
    cos_max = wp.max(c1, c2)
    return wp.vec3(0.0, cos_min, cos_max)


@wp.func
def star_radius_triangle(
    tri_idx: int,
    x: wp.vec3,
    r_max: float,
    verts: wp.array(dtype=wp.vec3),
    tris: wp.array(dtype=wp.vec3i),
    tri_normals: wp.array(dtype=wp.vec3),
    tri_mu: wp.array(dtype=float),
    tri_dirichlet: wp.array(dtype=int),
    adj_normals: wp.array(dtype=wp.vec3),
    adj_valid: wp.array(dtype=int),
) -> float:
    """Strict GPU implementation of Algorithm 3 (StarRadiusTriangle) in Miller et al. [2024]."""
    rt = r_max
    idx = tris[tri_idx]
    a = verts[idx[0]]
    b = verts[idx[1]]
    c = verts[idx[2]]

    x_closest = closest_point_triangle(x, a, b, c)
    d_closest = wp.length(x_closest - x)
    if d_closest >= rt:
        return rt

    # Dirichlet triangle: cannot penetrate
    if tri_dirichlet[tri_idx] != 0:
        return d_closest

    nt = tri_normals[tri_idx]

    # Check 3 edges for silhouette condition (lines 6-13)
    for e in range(3):
        if e == 0:
            p0, p1 = a, b
        elif e == 1:
            p0, p1 = b, c
        else:
            p0, p1 = c, a

        pe = closest_point_segment(x, p0, p1)
        v = pe - x
        de = wp.length(v)
        if de < rt:
            adj_id = tri_idx * 3 + e
            is_sil = adj_valid[adj_id] == 0
            if not is_sil:
                n_adj = adj_normals[adj_id]
                if wp.dot(v, nt) * wp.dot(v, n_adj) <= 0.0:
                    is_sil = True
            if is_sil:
                rt = wp.min(rt, de)

    mu = tri_mu[tri_idx]
    if mu <= 1.0e-12:
        return rt

    # Robin radius bound (Eq. 12, lines 16-23)
    x_farthest = farthest_point_triangle(x, a, b, c)
    d_farthest = wp.length(x_farthest - x)
    if d_closest < 1.0e-9 or d_farthest < 1.0e-9:
        return rt

    # Note: |n_t . (x - p)| / |x - p| = h / d
    h = wp.abs(wp.dot(nt, x - a))
    if h < 1.0e-9:
        return rt

    cos_min = wp.clamp(h / d_farthest, 0.0, 1.0)
    cos_max = wp.clamp(h / d_closest, 0.0, 1.0)
    mu_h = mu * h

    if wp.sqrt(mu_h) <= cos_min:
        return rt

    cos_opt = wp.clamp(wp.sqrt(mu_h / 3.0), cos_min, cos_max)
    denom = mu_h * cos_opt - cos_opt * cos_opt * cos_opt
    if denom > 1.0e-12:
        r_robin = (mu_h * h) / denom
        rt = wp.min(rt, r_robin)

    return rt


@wp.func
def visit_node(
    node_idx: int,
    x: wp.vec3,
    r_curr: float,
    node_bmin: wp.array(dtype=wp.vec3),
    node_bmax: wp.array(dtype=wp.vec3),
    node_cone_axis: wp.array(dtype=wp.vec3),
    node_cone_angle: wp.array(dtype=float),
    node_mu_min: wp.array(dtype=float),
    node_mu_max: wp.array(dtype=float),
    node_has_dirichlet: wp.array(dtype=int),
) -> wp.vec3:
    """Strict GPU implementation of Algorithm 4 (VisitNode).
    Returns vec3(should_visit (1.0/0.0), r_min, r_max).
    """
    bmin = node_bmin[node_idx]
    bmax = node_bmax[node_idx]
    dd = aabb_min_max_dist(x, bmin, bmax)
    d_min = dd[0]
    d_max = dd[1]

    if d_min >= r_curr:
        return wp.vec3(0.0, INF_F, INF_F)

    # If node contains any Dirichlet triangle, must visit with CPQ bounds
    if node_has_dirichlet[node_idx] != 0:
        return wp.vec3(1.0, d_min, d_max)

    sil_res = check_silhouette_and_cos_bounds(
        x, bmin, bmax, node_cone_axis[node_idx], node_cone_angle[node_idx]
    )
    if sil_res[0] > 0.5:
        return wp.vec3(1.0, d_min, INF_F)

    mu_max = node_mu_max[node_idx]
    if mu_max <= 1.0e-12:
        # Pure Neumann node with no silhouette: skip entirely!
        return wp.vec3(0.0, INF_F, INF_F)

    cos_min = sil_res[1]
    cos_max = sil_res[2]
    mu_min = node_mu_min[node_idx]

    # Line 7: conservative lower bound R_min
    if d_max <= cos_min / wp.max(mu_max, 1.0e-12):
        r_min = INF_F
    else:
        denom_min = 1.0 - cos_min / wp.max(mu_max * d_max, 1.0e-12)
        r_min = d_min / wp.max(denom_min, 1.0e-12)

    if r_min >= r_curr:
        return wp.vec3(0.0, r_min, INF_F)

    # Line 8: conservative upper bound R_max
    if mu_min <= 1.0e-12 or d_min <= cos_max / wp.max(mu_min, 1.0e-12):
        r_max = INF_F
    else:
        denom_max = 1.0 - cos_max / wp.max(mu_min * d_min, 1.0e-12)
        r_max = d_max / wp.max(denom_max, 1.0e-12)

    return wp.vec3(1.0, r_min, r_max)


@wp.func
def star_radius_snch(
    x: wp.vec3,
    r_init: float,
    verts: wp.array(dtype=wp.vec3),
    tris: wp.array(dtype=wp.vec3i),
    tri_normals: wp.array(dtype=wp.vec3),
    tri_mu: wp.array(dtype=float),
    tri_dirichlet: wp.array(dtype=int),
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
) -> float:
    """Iterative GPU traversal implementing Algorithm 2 (StarRadiusReflectingBoundary)."""
    r_curr = r_init
    if node_bmin.shape[0] == 0:
        return r_curr

    # Compact traversal stack (depth <= 28 suffices for >100M triangles without register spilling)
    stack_nodes = wp.vector(0, length=28, dtype=int)
    stack_dmin = wp.vector(0.0, length=28, dtype=float)
    stack_nodes[0] = 0
    stack_dmin[0] = 0.0
    sp = int(1)

    while sp > 0:
        sp = sp - 1
        n_idx = stack_nodes[sp]
        d_lb = stack_dmin[sp]

        if d_lb >= r_curr:
            continue

        tri_count = node_tri_count[n_idx]
        if tri_count > 0:
            tri_start = node_tri_start[n_idx]
            for k in range(tri_count):
                t_id = ordered_tris[tri_start + k]
                r_curr = star_radius_triangle(
                    t_id,
                    x,
                    r_curr,
                    verts,
                    tris,
                    tri_normals,
                    tri_mu,
                    tri_dirichlet,
                    adj_normals,
                    adj_valid,
                )
        else:
            left_idx = node_left[n_idx]
            right_idx = node_right[n_idx]

            v_left = visit_node(
                left_idx,
                x,
                r_curr,
                node_bmin,
                node_bmax,
                node_cone_axis,
                node_cone_angle,
                node_mu_min,
                node_mu_max,
                node_has_dirichlet,
            )
            visit_l = v_left[0] > 0.5
            if visit_l:
                r_curr = wp.min(r_curr, v_left[2])

            v_right = visit_node(
                right_idx,
                x,
                r_curr,
                node_bmin,
                node_bmax,
                node_cone_axis,
                node_cone_angle,
                node_mu_min,
                node_mu_max,
                node_has_dirichlet,
            )
            visit_r = v_right[0] > 0.5
            if visit_r:
                r_curr = wp.min(r_curr, v_right[2])

            if visit_l and visit_r:
                if v_left[1] < v_right[1]:
                    if sp < 27 and v_right[1] < r_curr:
                        stack_nodes[sp] = right_idx
                        stack_dmin[sp] = v_right[1]
                        sp = sp + 1
                    if sp < 27 and v_left[1] < r_curr:
                        stack_nodes[sp] = left_idx
                        stack_dmin[sp] = v_left[1]
                        sp = sp + 1
                else:
                    if sp < 27 and v_left[1] < r_curr:
                        stack_nodes[sp] = left_idx
                        stack_dmin[sp] = v_left[1]
                        sp = sp + 1
                    if sp < 27 and v_right[1] < r_curr:
                        stack_nodes[sp] = right_idx
                        stack_dmin[sp] = v_right[1]
                        sp = sp + 1
            elif visit_l:
                if sp < 27 and v_left[1] < r_curr:
                    stack_nodes[sp] = left_idx
                    stack_dmin[sp] = v_left[1]
                    sp = sp + 1
            elif visit_r:
                if sp < 27 and v_right[1] < r_curr:
                    stack_nodes[sp] = right_idx
                    stack_dmin[sp] = v_right[1]
                    sp = sp + 1

    return r_curr


@wp.func
def sample_triangle_cdf(u: float, cdf: wp.array(dtype=float)) -> int:
    """Binary search on triangle area CDF for O(log N) boundary point sampling (Query 4)."""
    lo = int(0)
    hi = cdf.shape[0] - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        if cdf[mid] < u:
            lo = mid + 1
        else:
            hi = mid
    return lo


class RobinSNCH:
    """CPU SAH builder + GPU Warp arrays for the Spatialized Normal Cone Hierarchy."""

    def __init__(
        self,
        vertices: np.ndarray,
        triangles: np.ndarray,
        mu: np.ndarray | float,
        dirichlet_mask: np.ndarray | None = None,
        device: str | wp.Device = "cuda:0",
        max_leaf_size: int = 8,
    ):
        self.device = wp.get_device(device)
        self.vertices_np = np.asarray(vertices, dtype=np.float32)
        self.triangles_np = np.asarray(triangles, dtype=np.int32)
        n_tris = len(self.triangles_np)

        if np.ndim(mu) == 0:
            self.mu_np = np.full(n_tris, float(mu), dtype=np.float32)
        else:
            self.mu_np = np.asarray(mu, dtype=np.float32)

        if dirichlet_mask is None:
            self.dirichlet_np = np.zeros(n_tris, dtype=np.int32)
        else:
            self.dirichlet_np = np.asarray(dirichlet_mask, dtype=np.int32)

        self.max_leaf_size = max_leaf_size

        # Geometry derived quantities
        v0 = self.vertices_np[self.triangles_np[:, 0]]
        v1 = self.vertices_np[self.triangles_np[:, 1]]
        v2 = self.vertices_np[self.triangles_np[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        dbl_area = np.linalg.norm(cross, axis=1)
        self.areas_np = (0.5 * dbl_area).astype(np.float32)
        safe_len = np.maximum(dbl_area, 1.0e-12)[:, None]
        self.normals_np = (cross / safe_len).astype(np.float32)

        # Total Robin boundary area & CDF for Query 4
        robin_areas = np.where(self.dirichlet_np == 0, self.areas_np, 0.0).astype(np.float64)
        self.total_robin_area = float(robin_areas.sum())
        if self.total_robin_area > 0.0:
            cdf = np.cumsum(robin_areas) / self.total_robin_area
            cdf[-1] = 1.0
        else:
            cdf = np.linspace(1.0 / max(n_tris, 1), 1.0, n_tris)
        self.robin_cdf_np = cdf.astype(np.float32)

        # Precompute edge adjacency for silhouette detection
        self.adj_normals_np, self.adj_valid_np = self._build_adjacency(
            self.triangles_np, self.normals_np
        )

        # Build SAH SNCH tree on CPU
        self._build_tree(v0, v1, v2)

        # Upload to Warp GPU arrays
        self._upload_to_gpu()

    @staticmethod
    def _build_adjacency(triangles: np.ndarray, normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n_tris = len(triangles)
        adj_normals = np.zeros((n_tris * 3, 3), dtype=np.float32)
        adj_valid = np.zeros(n_tris * 3, dtype=np.int32)
        edge_map: dict[tuple[int, int], list[tuple[int, int]]] = {}

        for t in range(n_tris):
            a, b, c = int(triangles[t, 0]), int(triangles[t, 1]), int(triangles[t, 2])
            for e, (u, v) in enumerate(((a, b), (b, c), (c, a))):
                key = (u, v) if u < v else (v, u)
                edge_map.setdefault(key, []).append((t, e))

        for entries in edge_map.values():
            if len(entries) == 2:
                (t0, e0), (t1, e1) = entries
                adj_normals[t0 * 3 + e0] = normals[t1]
                adj_valid[t0 * 3 + e0] = 1
                adj_normals[t1 * 3 + e1] = normals[t0]
                adj_valid[t1 * 3 + e1] = 1
        return adj_normals, adj_valid

    def _build_tree(self, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> None:
        n_tris = len(self.triangles_np)
        tri_bmin = np.minimum(np.minimum(v0, v1), v2)
        tri_bmax = np.maximum(np.maximum(v0, v1), v2)
        tri_cent = (v0 + v1 + v2) / 3.0

        ordered = np.arange(n_tris, dtype=np.int32)

        bmin_list: list[np.ndarray] = []
        bmax_list: list[np.ndarray] = []
        axis_list: list[np.ndarray] = []
        angle_list: list[float] = []
        mumin_list: list[float] = []
        mumax_list: list[float] = []
        has_d_list: list[int] = []
        left_list: list[int] = []
        right_list: list[int] = []
        start_list: list[int] = []
        count_list: list[int] = []

        def compute_cone(indices: np.ndarray) -> tuple[np.ndarray, float]:
            ns = self.normals_np[indices]
            mean_n = ns.sum(axis=0)
            norm = float(np.linalg.norm(mean_n))
            if norm < 1.0e-7:
                return np.array([0.0, 0.0, 1.0], dtype=np.float32), float(np.pi)
            axis = (mean_n / norm).astype(np.float32)
            dots = np.clip(ns @ axis, -1.0, 1.0)
            half_angle = float(np.arccos(float(dots.min())))
            return axis, half_angle

        def build_recursive(start: int, end: int) -> int:
            node_id = len(bmin_list)
            sub = ordered[start:end]
            n_sub = len(sub)

            nbmin = tri_bmin[sub].min(axis=0)
            nbmax = tri_bmax[sub].max(axis=0)
            axis, angle = compute_cone(sub)
            mu_sub = self.mu_np[sub]
            d_sub = self.dirichlet_np[sub]

            bmin_list.append(nbmin)
            bmax_list.append(nbmax)
            axis_list.append(axis)
            angle_list.append(angle)
            mumin_list.append(float(mu_sub.min()))
            mumax_list.append(float(mu_sub.max()))
            has_d_list.append(int(np.any(d_sub != 0)))
            left_list.append(-1)
            right_list.append(-1)
            start_list.append(start)
            count_list.append(0)

            if n_sub <= self.max_leaf_size:
                count_list[node_id] = n_sub
                return node_id

            # SAH-like binned split along longest centroid axis
            c_sub = tri_cent[sub]
            c_min = c_sub.min(axis=0)
            c_max = c_sub.max(axis=0)
            ext = c_max - c_min
            split_axis = int(np.argmax(ext))

            if ext[split_axis] < 1.0e-8:
                mid = start + n_sub // 2
            else:
                # 8-bin SAH evaluation
                n_bins = 8
                coords = c_sub[:, split_axis]
                best_cost = np.inf
                best_split = float(0.5 * (c_min[split_axis] + c_max[split_axis]))
                for b in range(1, n_bins):
                    thresh = c_min[split_axis] + ext[split_axis] * (b / n_bins)
                    l_mask = coords < thresh
                    n_l = int(l_mask.sum())
                    n_r = n_sub - n_l
                    if n_l == 0 or n_r == 0:
                        continue
                    l_ext = tri_bmax[sub[l_mask]].max(axis=0) - tri_bmin[sub[l_mask]].min(axis=0)
                    r_ext = tri_bmax[sub[~l_mask]].max(axis=0) - tri_bmin[sub[~l_mask]].min(axis=0)
                    sa_l = l_ext[0] * l_ext[1] + l_ext[1] * l_ext[2] + l_ext[2] * l_ext[0]
                    sa_r = r_ext[0] * r_ext[1] + r_ext[1] * r_ext[2] + r_ext[2] * r_ext[0]
                    cost = n_l * sa_l + n_r * sa_r
                    if cost < best_cost:
                        best_cost = cost
                        best_split = thresh

                l_mask = coords < best_split
                n_l = int(l_mask.sum())
                if n_l == 0 or n_l == n_sub:
                    order = np.argsort(coords)
                    ordered[start:end] = sub[order]
                    mid = start + n_sub // 2
                else:
                    ordered[start : start + n_l] = sub[l_mask]
                    ordered[start + n_l : end] = sub[~l_mask]
                    mid = start + n_l

            l_id = build_recursive(start, mid)
            r_id = build_recursive(mid, end)
            left_list[node_id] = l_id
            right_list[node_id] = r_id
            return node_id

        build_recursive(0, n_tris)

        self.ordered_tris_np = ordered
        self.node_bmin_np = np.asarray(bmin_list, dtype=np.float32)
        self.node_bmax_np = np.asarray(bmax_list, dtype=np.float32)
        self.node_cone_axis_np = np.asarray(axis_list, dtype=np.float32)
        self.node_cone_angle_np = np.asarray(angle_list, dtype=np.float32)
        self.node_mu_min_np = np.asarray(mumin_list, dtype=np.float32)
        self.node_mu_max_np = np.asarray(mumax_list, dtype=np.float32)
        self.node_has_dirichlet_np = np.asarray(has_d_list, dtype=np.int32)
        self.node_left_np = np.asarray(left_list, dtype=np.int32)
        self.node_right_np = np.asarray(right_list, dtype=np.int32)
        self.node_tri_start_np = np.asarray(start_list, dtype=np.int32)
        self.node_tri_count_np = np.asarray(count_list, dtype=np.int32)
        self.bbox_diag = float(np.linalg.norm(self.node_bmax_np[0] - self.node_bmin_np[0]))

    def _upload_to_gpu(self) -> None:
        dev = self.device
        self.verts = wp.array(self.vertices_np, dtype=wp.vec3, device=dev)
        self.tris = wp.array(self.triangles_np, dtype=wp.vec3i, device=dev)
        self.tri_normals = wp.array(self.normals_np, dtype=wp.vec3, device=dev)
        self.tri_areas = wp.array(self.areas_np, dtype=float, device=dev)
        self.tri_mu = wp.array(self.mu_np, dtype=float, device=dev)
        self.tri_dirichlet = wp.array(self.dirichlet_np, dtype=int, device=dev)
        self.adj_normals = wp.array(self.adj_normals_np, dtype=wp.vec3, device=dev)
        self.adj_valid = wp.array(self.adj_valid_np, dtype=int, device=dev)
        self.robin_cdf = wp.array(self.robin_cdf_np, dtype=float, device=dev)

        self.node_bmin = wp.array(self.node_bmin_np, dtype=wp.vec3, device=dev)
        self.node_bmax = wp.array(self.node_bmax_np, dtype=wp.vec3, device=dev)
        self.node_cone_axis = wp.array(self.node_cone_axis_np, dtype=wp.vec3, device=dev)
        self.node_cone_angle = wp.array(self.node_cone_angle_np, dtype=float, device=dev)
        self.node_mu_min = wp.array(self.node_mu_min_np, dtype=float, device=dev)
        self.node_mu_max = wp.array(self.node_mu_max_np, dtype=float, device=dev)
        self.node_has_dirichlet = wp.array(self.node_has_dirichlet_np, dtype=int, device=dev)
        self.node_left = wp.array(self.node_left_np, dtype=int, device=dev)
        self.node_right = wp.array(self.node_right_np, dtype=int, device=dev)
        self.node_tri_start = wp.array(self.node_tri_start_np, dtype=int, device=dev)
        self.node_tri_count = wp.array(self.node_tri_count_np, dtype=int, device=dev)
        self.ordered_tris = wp.array(self.ordered_tris_np, dtype=int, device=dev)

        # Warp native BVH meshes for Query (1) CPQ on Dirichlet and Query (3) raycast on Robin
        self.mesh_indices = wp.array(self.triangles_np.reshape(-1), dtype=int, device=dev)
        self.full_mesh = wp.Mesh(points=self.verts, indices=self.mesh_indices)

        d_tris = self.triangles_np[self.dirichlet_np != 0]
        self.has_dirichlet = len(d_tris) > 0
        if self.has_dirichlet:
            self.dirichlet_indices = wp.array(d_tris.reshape(-1), dtype=int, device=dev)
            self.dirichlet_mesh = wp.Mesh(points=self.verts, indices=self.dirichlet_indices)
        else:
            self.dirichlet_indices = wp.array(np.array([0, 0, 0], dtype=np.int32), dtype=int, device=dev)
            self.dirichlet_mesh = wp.Mesh(points=self.verts, indices=self.dirichlet_indices)

    def refit(self, new_vertices: np.ndarray) -> None:
        """Update vertex positions and refit SNCH bounds & Warp BVH for moving/deforming geometry."""
        self.vertices_np = np.asarray(new_vertices, dtype=np.float32)
        v0 = self.vertices_np[self.triangles_np[:, 0]]
        v1 = self.vertices_np[self.triangles_np[:, 1]]
        v2 = self.vertices_np[self.triangles_np[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        dbl_area = np.linalg.norm(cross, axis=1)
        safe_len = np.maximum(dbl_area, 1.0e-12)[:, None]
        self.normals_np = (cross / safe_len).astype(np.float32)
        self.adj_normals_np, self.adj_valid_np = self._build_adjacency(
            self.triangles_np, self.normals_np
        )
        self._build_tree(v0, v1, v2)
        self._upload_to_gpu()
