# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Lunar DEM horizon, UV sphere, and mesh normal helpers shared by lunar WoSt scenes."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OMNILRS_ASSET_DIR = ROOT / "asset" / "omnilrs_lunar"


def build_grid_mesh(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    uv_repeat: float,
):
    """Build a Counter-Clockwise (+Z up) triangle mesh with smooth normals and tiled UVs."""
    rows, cols = zs.shape
    grid_x, grid_y = np.meshgrid(xs, ys)
    points = np.stack([grid_x, grid_y, zs], axis=-1).reshape(-1, 3).astype(np.float32)

    r_idx = np.arange(rows - 1, dtype=np.int32)
    c_idx = np.arange(cols - 1, dtype=np.int32)
    rr, cc = np.meshgrid(r_idx, c_idx, indexing="ij")
    v00 = (rr * cols + cc).ravel()
    v01 = v00 + 1
    v10 = v00 + cols
    v11 = v10 + 1
    tri1 = np.stack([v00, v01, v11], axis=-1)
    tri2 = np.stack([v00, v11, v10], axis=-1)
    indices = np.concatenate([tri1, tri2], axis=0).ravel().astype(np.int32)

    dx = float(xs[1] - xs[0])
    dy = float(ys[1] - ys[0])
    dz_dy, dz_dx = np.gradient(zs, dy, dx)
    nx = -dz_dx
    ny = -dz_dy
    nz = np.ones_like(zs, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-12)
    normals = np.stack([nx * inv_len, ny * inv_len, nz * inv_len], axis=-1).reshape(-1, 3).astype(np.float32)

    u = np.linspace(0.0, uv_repeat, cols, dtype=np.float32)
    v = np.linspace(0.0, uv_repeat, rows, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    uvs = np.stack([uu, vv], axis=-1).reshape(-1, 2).astype(np.float32)
    return points, indices, normals, uvs


def build_outer_lunar_horizon(
    inner_half_x: float,
    inner_half_y: float,
    outer_radius: float = 110.0,
    grid_n: int = 180,
    uv_repeat: float = 32.0,
):
    """Build a seamless surrounding lunar cratered horizon."""
    xs = np.linspace(-outer_radius, outer_radius, grid_n, dtype=np.float32)
    ys = np.linspace(-outer_radius, outer_radius, grid_n, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)

    dx = np.maximum(np.abs(gx) - inner_half_x * 0.92, 0.0)
    dy = np.maximum(np.abs(gy) - inner_half_y * 0.92, 0.0)
    d_out = np.sqrt(dx * dx + dy * dy)
    blend = np.clip(d_out / 12.0, 0.0, 1.0)
    blend = blend * blend * (3.0 - 2.0 * blend)

    z = (
        1.8 * np.sin(gx * 0.06 + 0.5) * np.cos(gy * 0.055 - 0.3)
        + 1.1 * np.sin(gx * 0.13 - gy * 0.11 + 1.2)
        + 0.45 * np.cos(gx * 0.27 + gy * 0.23)
    )
    rng = np.random.default_rng(108)
    for _ in range(18):
        angle = float(rng.uniform(0.0, 2.0 * math.pi))
        dist = float(rng.uniform(22.0, outer_radius * 0.85))
        cx, cy = math.cos(angle) * dist, math.sin(angle) * dist
        cr = float(rng.uniform(6.0, 18.0))
        r = np.sqrt((gx - cx) ** 2 + (gy - cy) ** 2) / cr
        bowl = np.where(r < 1.0, -0.22 * cr * (1.0 - r * r), 0.0)
        rim = 0.08 * cr * np.exp(-((r - 1.05) ** 2) / 0.04)
        z = z + bowl + rim

    r_tot = np.sqrt(gx * gx + gy * gy)
    horizon_rise = 0.00020 * (r_tot**2)
    zs = np.where(d_out <= 0.01, -0.35, (z + horizon_rise + 0.15) * blend - 0.12 * (1.0 - blend)).astype(np.float32)
    return build_grid_mesh(xs, ys, zs, uv_repeat=uv_repeat)


def build_uv_sphere(radius: float = 7.0, lat_steps: int = 32, lon_steps: int = 48):
    """Build a UV-mapped sphere for rendering Earth in the black lunar sky."""
    lats = np.linspace(-0.5 * math.pi, 0.5 * math.pi, lat_steps + 1, dtype=np.float32)
    lons = np.linspace(0.0, 2.0 * math.pi, lon_steps + 1, dtype=np.float32)
    llon, llat = np.meshgrid(lons, lats)
    x = radius * np.cos(llat) * np.cos(llon)
    y = radius * np.cos(llat) * np.sin(llon)
    z = radius * np.sin(llat)
    pts = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    normals = (pts / max(radius, 1e-6)).astype(np.float32)
    u = (llon / (2.0 * math.pi)).astype(np.float32)
    v = (0.5 - llat / math.pi).astype(np.float32)
    uvs = np.stack([u, v], axis=-1).reshape(-1, 2)

    cols = lon_steps + 1
    tris = []
    for i in range(lat_steps):
        for j in range(lon_steps):
            p0 = i * cols + j
            p1 = p0 + 1
            p2 = (i + 1) * cols + j
            p3 = p2 + 1
            tris.append([p0, p1, p3])
            tris.append([p0, p3, p2])
    indices = np.asarray(tris, dtype=np.int32).ravel()
    return pts.astype(np.float32), indices, normals, uvs


def compute_mesh_normals(verts: np.ndarray, indices: np.ndarray) -> np.ndarray:
    tris = indices.reshape(-1, 3)
    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    normals = np.zeros_like(verts, dtype=np.float32)
    for k in range(3):
        np.add.at(normals, tris[:, k], fn)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    return normals
