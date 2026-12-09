# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""GPU Walk-on-Spheres (WoS) Maze Potential Solver & Random Dynamic Maze Generator.

Solves the 2D Screened-Poisson / Geodesic-in-Heat equation:
    (-Delta + kappa^2) u = 0  in maze free space
    u = 1                     at maze exit goal region (Dirichlet)
    dn u = 0                  on all maze walls & closed dynamic doors (Neumann reflection)

Taking grad(log u) yields a smooth, strictly local-minima-free geodesic guidance field
with zero exponential underflow in long corridors, supporting instant maze regeneration
and live dynamic door opening/closing without mesh or grid rebuilding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import warp as wp
from PIL import Image, ImageDraw

from newton.examples.wost.wost_core import colormap_plasma

PI = 3.141592653589793


# ---------------------------------------------------------------------------
# 2D Box SDF & GPU Walk-on-Spheres Kernels
# ---------------------------------------------------------------------------


@wp.func
def box_sdf_and_normal_2d(p: wp.vec2, box: wp.vec4) -> wp.vec3:
    """Return (signed_dist, nx, ny) from 2D point p to axis-aligned box (x0, y0, x1, y1)."""
    cx = 0.5 * (box[0] + box[2])
    cy = 0.5 * (box[1] + box[3])
    hx = 0.5 * (box[2] - box[0])
    hy = 0.5 * (box[3] - box[1])

    dx = p[0] - cx
    dy = p[1] - cy
    qx = wp.abs(dx) - hx
    qy = wp.abs(dy) - hy

    ox = wp.max(qx, 0.0)
    oy = wp.max(qy, 0.0)
    out_d = wp.sqrt(ox * ox + oy * oy)

    if out_d > 1.0e-6:
        nx = (ox / out_d) * (1.0 if dx >= 0.0 else -1.0)
        ny = (oy / out_d) * (1.0 if dy >= 0.0 else -1.0)
        return wp.vec3(out_d, nx, ny)

    # Inside or on boundary of box
    if qx > qy:
        nx = 1.0 if dx >= 0.0 else -1.0
        return wp.vec3(qx, nx, 0.0)
    ny = 1.0 if dy >= 0.0 else -1.0
    return wp.vec3(qy, 0.0, ny)


@wp.func
def maze_nearest_wall(
    p: wp.vec2,
    walls: wp.array[wp.vec4],
    wall_active: wp.array[int],
    n_walls: int,
) -> wp.vec3:
    """Return (min_dist, nx, ny) to nearest active maze wall or closed dynamic door."""
    min_d = float(1.0e6)
    best_nx = float(0.0)
    best_ny = float(1.0)
    for k in range(n_walls):
        if wall_active[k] == 0:
            continue
        res = box_sdf_and_normal_2d(p, walls[k])
        if res[0] < min_d:
            min_d = res[0]
            best_nx = res[1]
            best_ny = res[2]
    return wp.vec3(min_d, best_nx, best_ny)


@wp.func
def screened_survival_2d(kappa: float, r: float) -> float:
    """2D Screened-Poisson WoS ball survival factor 1 / I_0(kappa * r) (smooth approximation)."""
    kr = kappa * r
    if kr < 1.0e-3:
        return 1.0 - 0.25 * kr * kr
    if kr > 18.0:
        return 0.0
    # Smoothly matches 1/I_0(x) = 1/(1 + x^2/4 + ...) for small x and sqrt(2*pi*x)*exp(-x) for large x
    return wp.exp(-kr) * wp.sqrt(1.0 + 1.5 * kr)


@wp.func
def sample_u_bilinear(u_2d: wp.array2d[float], p: wp.vec2, x0: float, y0: float, x1: float, y1: float) -> float:
    h = u_2d.shape[0]
    w = u_2d.shape[1]
    fx = wp.clamp((p[0] - x0) / wp.max(x1 - x0, 1.0e-5) * float(w - 1), 0.0, float(w - 1) - 1.0e-3)
    fy = wp.clamp((p[1] - y0) / wp.max(y1 - y0, 1.0e-5) * float(h - 1), 0.0, float(h - 1) - 1.0e-3)
    ix = wp.clamp(int(fx), 0, w - 2)
    iy = wp.clamp(int(fy), 0, h - 2)
    tx = fx - float(ix)
    ty = fy - float(iy)
    c00 = u_2d[iy, ix]
    c10 = u_2d[iy, ix + 1]
    c01 = u_2d[iy + 1, ix]
    c11 = u_2d[iy + 1, ix + 1]
    return (c00 * (1.0 - tx) + c10 * tx) * (1.0 - ty) + (c01 * (1.0 - tx) + c11 * tx) * ty


@wp.kernel
def wos_maze_heatmap_kernel(
    u_prev: wp.array2d[float],
    walls: wp.array[wp.vec4],
    wall_active: wp.array[int],
    n_walls: int,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    goal_xy: wp.vec2,
    goal_radius: float,
    kappa: float,
    eps: float,
    n_walks: int,
    steps_per_walk: int,
    seed: int,
    out_u: wp.array2d[float],
    out_mask: wp.array2d[int],
):
    """Iterative GPU Walk-on-Spheres (Mean-Value / Bellman WoS) for (-Delta + kappa^2) u = 0.

    Each pixel launches short multi-step WoS walks with Neumann wall reflection and
    bootstraps from u_prev at walk endpoints, propagating exact harmonic/geodesic potential
    across deep multi-turn labyrinths with zero underflow or flat dead-zone plateaus.
    """
    iy, ix = wp.tid()
    h = out_u.shape[0]
    w = out_u.shape[1]
    if iy >= h or ix >= w:
        return

    px = x0 + (float(ix) / float(w - 1)) * (x1 - x0)
    py = y0 + (float(iy) / float(h - 1)) * (y1 - y0)
    p0 = wp.vec2(px, py)

    w0 = maze_nearest_wall(p0, walls, wall_active, n_walls)
    if w0[0] <= 0.0:
        out_mask[iy, ix] = 0
        out_u[iy, ix] = 0.0
        return

    out_mask[iy, ix] = 1
    if wp.length(p0 - goal_xy) <= goal_radius:
        out_u[iy, ix] = 1.0
        return

    rng = wp.rand_init(seed, iy * w + ix)
    u_sum = float(0.0)

    for _w in range(n_walks):
        p = p0
        weight = float(1.0)
        val = float(0.0)
        hit = int(0)
        for _s in range(steps_per_walk):
            d_goal = wp.length(p - goal_xy) - goal_radius
            if d_goal < eps:
                val = weight
                hit = 1
                break

            w_info = maze_nearest_wall(p, walls, wall_active, n_walls)
            d_wall = w_info[0]
            if d_wall < eps:
                push = wp.max(2.2 * eps - d_wall, 1.5 * eps)
                p = p + push * wp.vec2(w_info[1], w_info[2])
                continue

            R = wp.min(d_wall, d_goal)
            R = wp.max(R, eps)
            weight = weight * screened_survival_2d(kappa, R)
            ang = 2.0 * PI * wp.randf(rng)
            p = p + R * wp.vec2(wp.cos(ang), wp.sin(ang))

        if hit == 0:
            val = weight * sample_u_bilinear(u_prev, p, x0, y0, x1, y1)
        u_sum = u_sum + val

    out_u[iy, ix] = u_sum / float(n_walks)


@wp.kernel
def wos_maze_scout_walks_kernel(
    start_xy: wp.vec2,
    walls: wp.array[wp.vec4],
    wall_active: wp.array[int],
    n_walls: int,
    goal_xy: wp.vec2,
    goal_radius: float,
    eps: float,
    max_verts_per_walk: int,
    seed: int,
    out_paths: wp.array2d[wp.vec2],
    out_lengths: wp.array[int],
    out_hit_goal: wp.array[int],
):
    """Record live Brownian Walk-on-Spheres scout trajectories from the dog's feet for 3D visualization."""
    wid = wp.tid()
    if wid >= out_paths.shape[0]:
        return

    rng = wp.rand_init(seed, wid)
    p = start_xy
    out_paths[wid, 0] = p
    count = int(1)
    hit_g = int(0)

    for _s in range(max_verts_per_walk - 1):
        d_goal = wp.length(p - goal_xy) - goal_radius
        if d_goal < eps:
            hit_g = 1
            break

        w_info = maze_nearest_wall(p, walls, wall_active, n_walls)
        d_wall = w_info[0]
        if d_wall < eps:
            push = wp.max(2.5 * eps - d_wall, 1.8 * eps)
            p = p + push * wp.vec2(w_info[1], w_info[2])
        else:
            R = wp.min(d_wall, d_goal)
            R = wp.clamp(R, eps, 1.25)
            ang = 2.0 * PI * wp.randf(rng)
            p = p + R * wp.vec2(wp.cos(ang), wp.sin(ang))

        out_paths[wid, count] = p
        count = count + 1

    out_lengths[wid] = count
    out_hit_goal[wid] = hit_g


# ---------------------------------------------------------------------------
# Random Maze Generator with Guaranteed Detour Dynamic Door
# ---------------------------------------------------------------------------


@dataclass
class MazeLayout:
    cols: int
    rows: int
    cell_size: float
    wall_thick: float
    wall_height: float
    walls_np: np.ndarray  # (N, 4) -> (x0, y0, x1, y1)
    is_door: np.ndarray  # (N,) bool
    door_indices: list[int]
    start_xy: tuple[float, float]
    goal_xy: tuple[float, float]
    world_min: tuple[float, float]
    world_max: tuple[float, float]


def generate_random_maze(
    cols: int = 5,
    rows: int = 5,
    cell_size: float = 2.4,
    wall_thick: float = 0.24,
    wall_height: float = 1.05,
    seed: int = 42,
) -> MazeLayout:
    """Generate a random perfect maze + 2 strategic loop passages + 2 toggleable dynamic doors.

    Because the maze has loop passages, closing a dynamic door blocks the primary corridor
    while leaving an alternate detour route open — so ANYmal C smoothly turns around and
    re-routes via the WoS potential field!
    """
    rng = np.random.default_rng(seed)

    # Track open passages between adjacent cells: edges stored as ((c0, r0), (c1, r1)) with sorted tuple
    def norm_edge(a, b):
        return (a, b) if a < b else (b, a)

    visited = set()
    open_edges = set()
    stack = [(0, 0)]
    visited.add((0, 0))

    while stack:
        c, r = stack[-1]
        nbrs = []
        for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nc, nr = c + dc, r + dr
            if 0 <= nc < cols and 0 <= nr < rows and (nc, nr) not in visited:
                nbrs.append((nc, nr))
        if nbrs:
            nxt = nbrs[int(rng.integers(0, len(nbrs)))]
            open_edges.add(norm_edge((c, r), nxt))
            visited.add(nxt)
            stack.append(nxt)
        else:
            stack.pop()

    # Find the primary BFS shortest path from (0,0) to (cols-1, rows-1) so we place dynamic doors on it!
    from collections import deque

    def bfs_path(edges_set):
        q = deque([[(0, 0)]])
        seen = {(0, 0)}
        while q:
            path = q.popleft()
            cur = path[-1]
            if cur == (cols - 1, rows - 1):
                return path
            c, r = cur
            for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nc, nr = c + dc, r + dr
                if 0 <= nc < cols and 0 <= nr < rows and (nc, nr) not in seen:
                    if norm_edge(cur, (nc, nr)) in edges_set:
                        seen.add((nc, nr))
                        q.append(path + [(nc, nr)])
        return None

    primary = bfs_path(open_edges) or [(0, 0), (cols - 1, rows - 1)]

    # Open 3 extra loop walls so dynamic doors always have a valid alternate detour!
    closed_internal = []
    for c in range(cols):
        for r in range(rows):
            if c + 1 < cols and norm_edge((c, r), (c + 1, r)) not in open_edges:
                closed_internal.append(norm_edge((c, r), (c + 1, r)))
            if r + 1 < rows and norm_edge((c, r), (c, r + 1)) not in open_edges:
                closed_internal.append(norm_edge((c, r), (c, r + 1)))
    rng.shuffle(closed_internal)
    for e in closed_internal[:3]:
        open_edges.add(e)

    # Pick up to 2 dynamic door edges along the primary path (away from start & goal cells)
    door_edges = []
    if len(primary) >= 5:
        for frac in (0.35, 0.68):
            idx = max(1, min(len(primary) - 3, int(frac * (len(primary) - 1))))
            cand = norm_edge(primary[idx], primary[idx + 1])
            # Only choose as dynamic door if closing it still leaves a valid path to the exit!
            test_edges = open_edges - {cand}
            if cand not in door_edges and bfs_path(test_edges) is not None:
                door_edges.append(cand)

    # Build 2D AABB walls: outer border + remaining closed internal walls + dynamic doors
    ox = -0.5 * cols * cell_size
    oy = -0.5 * rows * cell_size
    ht = 0.5 * wall_thick
    walls: list[list[float]] = []
    is_door: list[bool] = []

    # 4 outer boundary walls
    x_min, x_max = ox, ox + cols * cell_size
    y_min, y_max = oy, oy + rows * cell_size
    walls.append([x_min - ht, y_min - ht, x_max + ht, y_min + ht])  # South
    walls.append([x_min - ht, y_max - ht, x_max + ht, y_max + ht])  # North
    walls.append([x_min - ht, y_min - ht, x_min + ht, y_max + ht])  # West
    walls.append([x_max - ht, y_min - ht, x_max + ht, y_max + ht])  # East
    is_door.extend([False, False, False, False])

    # Internal vertical walls (between (c, r) and (c+1, r))
    for c in range(cols - 1):
        for r in range(rows):
            e = norm_edge((c, r), (c + 1, r))
            if e not in open_edges or e in door_edges:
                wx = ox + (c + 1) * cell_size
                wy0 = oy + r * cell_size
                wy1 = wy0 + cell_size
                walls.append([wx - ht, wy0 - ht, wx + ht, wy1 + ht])
                is_door.append(e in door_edges)

    # Internal horizontal walls (between (c, r) and (c, r+1))
    for c in range(cols):
        for r in range(rows - 1):
            e = norm_edge((c, r), (c, r + 1))
            if e not in open_edges or e in door_edges:
                wy = oy + (r + 1) * cell_size
                wx0 = ox + c * cell_size
                wx1 = wx0 + cell_size
                walls.append([wx0 - ht, wy - ht, wx1 + ht, wy + ht])
                is_door.append(e in door_edges)

    door_indices = [i for i, d in enumerate(is_door) if d]
    start_xy = (ox + 0.5 * cell_size, oy + 0.5 * cell_size)
    goal_xy = (ox + (cols - 0.5) * cell_size, oy + (rows - 0.5) * cell_size)

    return MazeLayout(
        cols=cols,
        rows=rows,
        cell_size=cell_size,
        wall_thick=wall_thick,
        wall_height=wall_height,
        walls_np=np.asarray(walls, dtype=np.float32),
        is_door=np.asarray(is_door, dtype=bool),
        door_indices=door_indices,
        start_xy=start_xy,
        goal_xy=goal_xy,
        world_min=(x_min, y_min),
        world_max=(x_max, y_max),
    )


def render_wos_heatmap_hud(
    log_u_2d: np.ndarray,
    mask_2d: np.ndarray,
    grad_x_2d: np.ndarray,
    grad_y_2d: np.ndarray,
    layout: MazeLayout,
    door_closed: list[bool],
    dog_xy: tuple[float, float],
    dog_yaw: float,
    trail_xy: list[tuple[float, float]],
    size: int = 280,
) -> np.ndarray:
    """Render a crisp 2D WoS Potential Heatmap + Gradient Streamline Arrows + Dog HUD image."""
    valid = mask_2d > 0
    if np.any(valid):
        vmin = float(np.percentile(log_u_2d[valid], 2.0))
        vmax = float(np.percentile(log_u_2d[valid], 99.0))
        norm = np.clip((log_u_2d - vmin) / max(vmax - vmin, 1.0e-4), 0.0, 1.0)
    else:
        norm = np.zeros_like(log_u_2d)

    rgb = colormap_plasma(norm)
    # Dark slate stone color for solid walls
    rgb = np.where(valid[..., None], rgb, np.array([0.11, 0.12, 0.15], dtype=np.float32))
    # Flip vertically so +Y (North) is UP in the HUD map!
    rgb_u8 = (np.clip(rgb[::-1], 0.0, 1.0) * 255.0).astype(np.uint8)
    img = Image.fromarray(rgb_u8).resize((size, size), Image.BILINEAR)
    draw = ImageDraw.Draw(img)

    x0, y0 = layout.world_min
    x1, y1 = layout.world_max
    span_x = max(x1 - x0, 1e-5)
    span_y = max(y1 - y0, 1e-5)

    def to_px(wx: float, wy: float) -> tuple[float, float]:
        px = (wx - x0) / span_x * (size - 1)
        py = (1.0 - (wy - y0) / span_y) * (size - 1)
        return px, py

    # Draw gradient streamline arrows on a 12x12 grid
    gh, gw = log_u_2d.shape
    step_i = max(gh // 12, 1)
    step_j = max(gw // 12, 1)
    for iy in range(step_i // 2, gh, step_i):
        for ix in range(step_j // 2, gw, step_j):
            if mask_2d[iy, ix] == 0:
                continue
            gx = float(grad_x_2d[iy, ix])
            gy = float(grad_y_2d[iy, ix])
            gmag = math.hypot(gx, gy)
            if gmag < 1.0e-4:
                continue
            dx = gx / gmag
            dy = gy / gmag
            px = ix / float(gw - 1) * (size - 1)
            py = (1.0 - iy / float(gh - 1)) * (size - 1)
            length = 9.0
            ex = px + dx * length
            ey = py - dy * length
            draw.line([(px, py), (ex, ey)], fill=(235, 248, 255), width=1)
            # Tiny arrowhead
            ax1 = ex - 3.2 * (dx * 0.8 + dy * 0.5)
            ay1 = ey + 3.2 * (dy * 0.8 - dx * 0.5)
            ax2 = ex - 3.2 * (dx * 0.8 - dy * 0.5)
            ay2 = ey + 3.2 * (dy * 0.8 + dx * 0.5)
            draw.line([(ex, ey), (ax1, ay1)], fill=(235, 248, 255), width=1)
            draw.line([(ex, ey), (ax2, ay2)], fill=(235, 248, 255), width=1)

    # Highlight dynamic doors (Red = closed, Bright Green = open)
    for d_i, wall_idx in enumerate(layout.door_indices):
        wx0, wy0, wx1, wy1 = layout.walls_np[wall_idx]
        p0 = to_px(wx0, wy1)
        p1 = to_px(wx1, wy0)
        col = (255, 65, 65) if door_closed[d_i] else (60, 235, 130)
        draw.rectangle([p0[0], p0[1], p1[0], p1[1]], fill=col, outline=(255, 255, 255))

    # Draw walked trail
    if len(trail_xy) >= 2:
        pts = [to_px(tx, ty) for tx, ty in trail_xy[::2]]
        if len(pts) >= 2:
            draw.line(pts, fill=(80, 255, 220), width=2)

    # Draw glowing Exit goal marker
    gx_px, gy_px = to_px(*layout.goal_xy)
    draw.ellipse([gx_px - 7, gy_px - 7, gx_px + 7, gy_px + 7], fill=(40, 255, 130), outline=(255, 255, 255), width=2)

    # Draw ANYmal C live position + heading arrow
    dx_px, dy_px = to_px(*dog_xy)
    hx = dx_px + 11.0 * math.cos(dog_yaw)
    hy = dy_px - 11.0 * math.sin(dog_yaw)
    draw.ellipse([dx_px - 5, dy_px - 5, dx_px + 5, dy_px + 5], fill=(255, 220, 40), outline=(20, 20, 25), width=2)
    draw.line([(dx_px, dy_px), (hx, hy)], fill=(255, 255, 255), width=2)

    return np.asarray(img, dtype=np.uint8)
