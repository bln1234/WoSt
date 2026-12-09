# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Triangle geometry queries for nonconvex Robin walk on stars.

The per-triangle plane bound is deliberately more conservative than the
normal-cone hierarchy in Miller et al. (2024). Silhouette edges are queried
through Warp's triangle BVH. Neither a box nor a cylinder defines the domain.
"""

import numpy as np
import warp as wp


@wp.struct
class TriangleRayHit:
    result: bool
    t: float
    face: int
    normal: wp.vec3


@wp.func
def triangle_ray(mesh: wp.uint64, start: wp.vec3, direction: wp.vec3, max_t: float):
    """BVH ray query with double-precision triangle predicates for CSG slivers."""
    result = TriangleRayHit()
    result.result = False
    result.t = max_t
    result.face = -1
    end = start + max_t * direction
    low = wp.vec3(wp.min(start[0], end[0]), wp.min(start[1], end[1]), wp.min(start[2], end[2])) - wp.vec3(1e-6)
    high = wp.vec3(wp.max(start[0], end[0]), wp.max(start[1], end[1]), wp.max(start[2], end[2])) + wp.vec3(1e-6)
    query = wp.mesh_query_aabb(mesh, low, high)
    face = int(0)
    origin = wp.vec3d(wp.float64(start[0]), wp.float64(start[1]), wp.float64(start[2]))
    ray = wp.vec3d(wp.float64(direction[0]), wp.float64(direction[1]), wp.float64(direction[2]))
    closest = wp.float64(max_t)
    while wp.mesh_query_aabb_next(query, face):
        af = wp.mesh_get_point(mesh, 3 * face)
        bf = wp.mesh_get_point(mesh, 3 * face + 1)
        cf = wp.mesh_get_point(mesh, 3 * face + 2)
        a = wp.vec3d(wp.float64(af[0]), wp.float64(af[1]), wp.float64(af[2]))
        b = wp.vec3d(wp.float64(bf[0]), wp.float64(bf[1]), wp.float64(bf[2]))
        c = wp.vec3d(wp.float64(cf[0]), wp.float64(cf[1]), wp.float64(cf[2]))
        ab, ac = b - a, c - a
        p = wp.cross(ray, ac)
        determinant = wp.dot(ab, p)
        if wp.abs(determinant) > wp.float64(1e-30):
            inv = wp.float64(1.0) / determinant
            offset = origin - a
            u = wp.dot(offset, p) * inv
            q = wp.cross(offset, ab)
            v = wp.dot(ray, q) * inv
            t = wp.dot(ac, q) * inv
            if u >= wp.float64(-1e-12) and v >= wp.float64(-1e-12) and u + v <= wp.float64(1.0 + 1e-12):
                if t >= wp.float64(0.0) and t < closest:
                    closest = t
                    result.result = True
                    result.face = face
                    result.t = float(t)
                    normal = wp.normalize(wp.cross(ab, ac))
                    result.normal = wp.vec3(float(normal[0]), float(normal[1]), float(normal[2]))
    return result


@wp.func
def closest_triangle(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = wp.dot(ab, ap), wp.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return a
    bp = p - b
    d3, d4 = wp.dot(ab, bp), wp.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        return a + d1 / wp.max(d1 - d3, 1.0e-30) * ab
    cp = p - c
    d5, d6 = wp.dot(ab, cp), wp.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        return a + d2 / wp.max(d2 - d6, 1.0e-30) * ac
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and d4 - d3 >= 0.0 and d5 - d6 >= 0.0:
        return b + (d4 - d3) / wp.max(d4 - d3 + d5 - d6, 1.0e-30) * (c - b)
    total = wp.max(va + vb + vc, 1.0e-30)
    return a + vb / total * ab + vc / total * ac


@wp.func
def segment_distance(p: wp.vec3, a: wp.vec3, b: wp.vec3):
    edge = b - a
    t = wp.clamp(wp.dot(p - a, edge) / wp.max(wp.dot(edge, edge), 1.0e-30), 0.0, 1.0)
    return wp.length(p - a - t * edge)


@wp.func
def mesh_star_radius(
    mesh: wp.uint64,
    normals: wp.array[wp.vec3],
    adjacent: wp.array2d[int],
    x: wp.vec3,
    initial_radius: float,
    mu: float,
    epsilon: float,
):
    radius = initial_radius
    query = wp.mesh_query_aabb(mesh, x - wp.vec3(radius), x + wp.vec3(radius))
    face = int(0)
    while wp.mesh_query_aabb_next(query, face):
        # mesh_get_point takes a FACE-VERTEX offset and dereferences the
        # index buffer itself (not a point-buffer index).
        a = wp.mesh_get_point(mesh, 3 * face)
        b = wp.mesh_get_point(mesh, 3 * face + 1)
        c = wp.mesh_get_point(mesh, 3 * face + 2)
        # A triangle-AABB lower bound is safer than float32 barycentric
        # projection for the extremely thin slivers produced by exact CSG.
        # Underestimating this distance only makes the star smaller.
        low = wp.vec3(
            wp.min(a[0], wp.min(b[0], c[0])), wp.min(a[1], wp.min(b[1], c[1])), wp.min(a[2], wp.min(b[2], c[2]))
        )
        high = wp.vec3(
            wp.max(a[0], wp.max(b[0], c[0])), wp.max(a[1], wp.max(b[1], c[1])), wp.max(a[2], wp.max(b[2], c[2]))
        )
        delta = wp.vec3(0.0)
        for axis in range(3):
            delta[axis] = wp.max(0.0, wp.max(low[axis] - x[axis], x[axis] - high[axis]))
        distance = wp.length(delta)
        if distance > radius:
            continue
        normal = normals[face]
        plane_distance = wp.dot(normal, a - x)
        if plane_distance > 0.0 and mu > 0.0:
            # For an exiting ray, cos(theta)=plane_distance/r. Therefore
            # mu*G/P <= mu*4*R^2/(27*plane_distance). Excluding the triangle
            # altogether (R<distance) is also sufficient. Unlike the old
            # cylinder bound this remains valid near a nonconvex feature.
            # 3 < 27/4 leaves a numerical margin for grazing intersections.
            bound = wp.max(distance * 0.99, wp.sqrt(3.0 * plane_distance / mu))
            radius = wp.min(radius, bound)
        for edge in range(3):
            other = adjacent[face, edge]
            start = a
            end = b
            if edge == 1:
                start, end = b, c
            elif edge == 2:
                start, end = c, a
            side0 = wp.dot(normal, x - start)
            side1 = wp.dot(normals[other], x - start)
            if (side0 < 0.0 and side1 > 0.0) or (side0 > 0.0 and side1 < 0.0):
                radius = wp.min(radius, 0.9999 * segment_distance(x, start, end))
    # As in epsilon-regularized WoSt, tiny silhouette regions have a floor.
    return wp.max(radius, epsilon * 0.1)


@wp.func
def safely_inside(mesh: wp.uint64, x: wp.vec3, diameter: float, epsilon: float):
    check = wp.mesh_query_point_sign_parity(mesh, x, diameter)
    valid = check.result and check.sign < 0.0
    # Closest-point projection is poorly conditioned on very thin CSG
    # triangles. Six independent ray exits certify an interior starting point
    # without trusting a spurious nonzero projected distance at a vertex.
    if valid:
        for axis in range(3):
            for side in range(2):
                direction = wp.vec3(0.0)
                direction[axis] = wp.where(side == 0, -1.0, 1.0)
                hit = triangle_ray(mesh, x, direction, diameter)
                if not hit.result:
                    valid = False
                elif hit.t < epsilon * 0.05 or wp.dot(hit.normal, direction) <= 0.0:
                    valid = False
    return valid


@wp.kernel
def interior_queries(
    mesh: wp.uint64,
    candidates: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    faces: wp.array[int],
    epsilon: float,
    diameter: float,
    result: wp.array[wp.vec3],
    valid: wp.array[int],
):
    i = wp.tid()
    p = candidates[i]
    normal = normals[i]
    x = p - epsilon * normal
    if safely_inside(mesh, x, diameter, epsilon):
        result[i] = x
        valid[i] = 1
    elif faces[i] >= 0:
        # At a sharp vertex, an averaged normal can point outside. Approach
        # the vertex through an adjacent face's interior instead.
        face = faces[i]
        a = wp.mesh_get_point(mesh, 3 * face)
        b = wp.mesh_get_point(mesh, 3 * face + 1)
        c = wp.mesh_get_point(mesh, 3 * face + 2)
        n = wp.normalize(wp.cross(b - a, c - a))
        x = 0.99 * p + 0.01 * (a + b + c) / 3.0 - epsilon * n
        if safely_inside(mesh, x, diameter, epsilon):
            result[i] = x
            valid[i] = 1
        else:
            # Very small Boolean slivers: use the face centre, reducing the
            # offset until it is demonstrably inside the actual mesh.
            offset = float(epsilon)
            for _attempt in range(8):
                x = (a + b + c) / 3.0 - offset * n
                if safely_inside(mesh, x, diameter, epsilon):
                    result[i] = x
                    valid[i] = 1
                    break
                offset *= 0.5
        if valid[i] == 0:
            # Boolean vertices can border tiny sliver faces. Search only a
            # 2-epsilon neighborhood for a verifiably interior cache location.
            # Parity alone can classify an exactly-on-surface float as inside.
            for attempt in range(64):
                z = 1.0 - 2.0 * (float(attempt) + 0.5) / 64.0
                angle = float(attempt) * 2.39996323
                radial = wp.sqrt(1.0 - z * z)
                jitter = wp.vec3(radial * wp.cos(angle), radial * wp.sin(angle), z)
                x = p + 2.0 * epsilon * jitter
                if safely_inside(mesh, x, diameter, epsilon):
                    result[i] = x
                    valid[i] = 1
                    break


def triangle_topology(points, triangles):
    """Validate a closed oriented surface and return normals and face adjacency."""
    points = np.asarray(points, dtype=np.float32)
    triangles = np.asarray(triangles, dtype=np.int32).reshape(-1, 3)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Mesh points must be finite 3-D positions")
    if len(triangles) == 0 or triangles.min() < 0 or triangles.max() >= len(points):
        raise ValueError("Invalid thermal triangle indices")
    cross = np.cross(
        points[triangles[:, 1]].astype(float) - points[triangles[:, 0]],
        points[triangles[:, 2]].astype(float) - points[triangles[:, 0]],
    )
    lengths = np.linalg.norm(cross, axis=1)
    if np.any(lengths < 1e-20):
        raise ValueError("Thermal boundary contains a degenerate triangle")
    signed_volume = np.einsum("ij,ij->i", points[triangles[:, 0]], cross).sum() / 6.0
    if signed_volume <= 0:
        raise ValueError("Thermal boundary must have outward triangle winding")
    adjacency = np.full((len(triangles), 3), -1, dtype=np.int32)
    edges = {}
    for face, triangle in enumerate(triangles):
        for side in range(3):
            a, b = int(triangle[side]), int(triangle[(side + 1) % 3])
            edges.setdefault((min(a, b), max(a, b)), []).append((face, side, a < b))
    for entries in edges.values():
        if len(entries) != 2 or entries[0][2] == entries[1][2]:
            raise ValueError("Thermal boundary must be closed, consistently wound and manifold")
        (a, side_a, _), (b, side_b, _) = entries
        adjacency[a, side_a], adjacency[b, side_b] = b, a
    return cross / lengths[:, None], adjacency, lengths / 2.0, float(signed_volume)


class MeshDomain:
    """Actual triangle boundary and an unstructured temperature-query cache."""

    def __init__(self, points, triangles, device, epsilon=1e-5, spacing=0.06, interior_count=2048):
        if not np.isfinite([epsilon, spacing]).all() or min(epsilon, spacing) <= 0 or interior_count < 0:
            raise ValueError("Mesh epsilon/spacing must be positive and interior query count nonnegative")
        self.device = wp.get_device(device)
        self.points = np.asarray(points, dtype=np.float32)
        self.triangles = np.asarray(triangles, dtype=np.int32).reshape(-1, 3)
        normals, adjacency, self.areas, self.volume = triangle_topology(self.points, self.triangles)
        self.normals_host = normals
        self.epsilon, self.spacing = epsilon, spacing
        self.diameter = float(np.linalg.norm(np.ptp(self.points, axis=0))) * 1.01
        self.mesh = wp.Mesh(
            points=wp.array(self.points, dtype=wp.vec3, device=self.device),
            indices=wp.array(self.triangles.ravel(), dtype=int, device=self.device),
        )
        self.normals = wp.array(normals, dtype=wp.vec3, device=self.device)
        self.adjacent = wp.array(adjacency, dtype=int, device=self.device)
        vertex_normals = np.zeros_like(self.points, dtype=float)
        owner = np.zeros(len(self.points), dtype=np.int32)
        for corner in range(3):
            np.add.at(vertex_normals, self.triangles[:, corner], normals * self.areas[:, None])
        for face in np.argsort(self.areas):
            owner[self.triangles[face]] = face
        vertex_normals /= np.maximum(np.linalg.norm(vertex_normals, axis=1, keepdims=True), 1e-30)
        candidates = list(self.points)
        directions = list(vertex_normals)
        owners = list(owner)
        # Add points along long actual edges, so a low-poly 1-m support rod
        # does not have just its two ends in the transient cache.
        seen = set()
        for face, triangle in enumerate(self.triangles):
            for side in range(3):
                a, b = sorted((int(triangle[side]), int(triangle[(side + 1) % 3])))
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                divisions = int(np.ceil(np.linalg.norm(self.points[b] - self.points[a]) / spacing))
                for t in np.linspace(0, 1, divisions + 1)[1:-1]:
                    candidates.append((1 - t) * self.points[a] + t * self.points[b])
                    direction = vertex_normals[a] + vertex_normals[b]
                    directions.append(direction / max(np.linalg.norm(direction), 1e-30))
                    owners.append(face)
        # Area-stratified surface queries improve interpolation on broad panels.
        rng = np.random.default_rng(418)
        for face in np.flatnonzero(self.areas > spacing**2):
            for _ in range(int(np.ceil(self.areas[face] / spacing**2))):
                u, v = rng.random(2)
                if u + v > 1:
                    u, v = 1 - u, 1 - v
                a, b, c = self.points[self.triangles[face]]
                candidates.append(a + u * (b - a) + v * (c - a))
                directions.append(normals[face])
                owners.append(face)
        surface_count = len(candidates)
        # Rejection samples are cache queries, not cells or thermal elements.
        # AABB is used only to propose points; parity against triangles decides
        # whether any proposed point belongs to the actual solid.
        low, high = self.points.min(axis=0), self.points.max(axis=0)
        proposed = rng.uniform(low, high, (max(interior_count * 16, 1), 3))
        candidates.extend(proposed)
        directions.extend(np.zeros_like(proposed))
        owners.extend(np.full(len(proposed), -1))
        count = len(candidates)
        result = wp.zeros(count, dtype=wp.vec3, device=self.device)
        valid = wp.zeros(count, dtype=int, device=self.device)
        wp.launch(
            interior_queries,
            count,
            inputs=[
                self.mesh.id,
                wp.array(np.asarray(candidates), dtype=wp.vec3, device=self.device),
                wp.array(np.asarray(directions), dtype=wp.vec3, device=self.device),
                wp.array(np.asarray(owners), dtype=int, device=self.device),
                epsilon,
                self.diameter,
                result,
                valid,
            ],
            device=self.device,
        )
        mask = valid.numpy().astype(bool)
        if not mask[: len(self.points)].all():
            raise ValueError(
                f"Could not place {np.count_nonzero(~mask[: len(self.points)])} vertex queries inside the mesh"
            )
        data = result.numpy()
        surface = data[:surface_count][mask[:surface_count]]
        interior = data[surface_count:][mask[surface_count:]][:interior_count]
        self.queries_host = np.concatenate([surface, interior])
        self.interior_start = len(surface)
        self.queries = wp.array(self.queries_host, dtype=wp.vec3, device=self.device)
        self.grid = wp.HashGrid(64, 64, 64, device=self.device)
        self.grid.build(self.queries, spacing)
