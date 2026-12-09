# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Stage 7: Validation & Benchmark Suite reproducing Paper Section 7 (Miller et al., SIGGRAPH 2024).

Tests:
1. Analytic 3D Sphere BVP (Dirichlet, Robin constant, Robin + volumetric source) & O(1/sqrt(N)) convergence
2. Russian Roulette ablation (Paper Fig. 3): mu in {0.05, 0.15, 1.5, 10.0}
3. Epsilon-shell sensitivity (Paper Fig. 11): eps in {1e-1, 1e-2, 1e-4}
4. Variance reduction comparison (Paper Section 6 / Fig. 10): Base WoSt vs BVC vs Reverse WoSt
5. SNCH sublinear scaling test across increasing triangle counts
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import trimesh
import warp as wp

from .decomposed_solver import DecomposedRobinSolver
from .snch import RobinSNCH
from .solver import RobinWoStSolver


def make_icosphere(radius: float = 1.0, subdivisions: int = 3) -> tuple[np.ndarray, np.ndarray]:
    mesh = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
    return mesh.vertices.astype(np.float32), mesh.faces.astype(np.int32)


def test_analytic_convergence(device: str = "cuda:0") -> dict:
    """Test 1: 3D Unit Sphere with uniform volumetric source f=6 and Robin BC (mu=1.5, T_env=300).

    Exact analytic solution for -nabla^2 u = f0 on ball R=1 with du/dn_in - mu*u = -mu*T_env:
        u(r) = T_env + (f0 / 6) * (1 - r^2) + f0 / (3 * mu)
    Check:
        -nabla^2 u = f0
        At r=1: du/dr = -f0/3 => du/dn_in = +f0/3
        du/dn_in - mu*u(1) = f0/3 - mu*(T_env + f0/(3*mu)) = -mu*T_env (EXACT!)
    """
    verts, tris = make_icosphere(radius=1.0, subdivisions=3)
    mu_val = 1.5
    t_env = 300.0
    f0 = 60.0
    h_val = -mu_val * t_env

    snch = RobinSNCH(verts, tris, mu=mu_val, device=device)
    solver = RobinWoStSolver(snch, tri_h=h_val, uniform_source=f0, epsilon=1.0e-3)

    # Query points along radial line inside unit sphere
    radii = np.linspace(0.0, 0.85, 64, dtype=np.float32)
    q_pts = np.stack([radii, np.zeros_like(radii), np.zeros_like(radii)], axis=1)
    u_exact = t_env + (f0 / 6.0) * (1.0 - radii**2) + f0 / (3.0 * mu_val)

    results = []
    for n_walks in (16, 64, 256, 1024):
        t0 = time.perf_counter()
        res = solver.solve(q_pts, n_walks=n_walks, max_steps=1024, use_russian_roulette=True, seed=100 + n_walks)
        dt = time.perf_counter() - t0
        rmse = float(np.sqrt(np.mean((res["mean"] - u_exact) ** 2)))
        rel_err = rmse / float(np.mean(u_exact))
        results.append(
            {
                "n_walks": n_walks,
                "rmse": rmse,
                "rel_err": rel_err,
                "avg_steps": float(np.mean(res["avg_steps"])),
                "time_s": dt,
            }
        )

    # Also verify pure Dirichlet constant + source: u(r) = 200 + (f0/6)*(1 - r^2)
    snch_d = RobinSNCH(verts, tris, mu=0.0, dirichlet_mask=np.ones(len(tris), dtype=np.int32), device=device)
    solver_d = RobinWoStSolver(snch_d, tri_g=200.0, uniform_source=f0, epsilon=1.0e-3)
    res_d = solver_d.solve(q_pts, n_walks=512, max_steps=1024, seed=99)
    u_exact_d = 200.0 + (f0 / 6.0) * (1.0 - radii**2)
    dirichlet_rmse = float(np.sqrt(np.mean((res_d["mean"] - u_exact_d) ** 2)))

    return {
        "robin_poisson_convergence": results,
        "dirichlet_poisson_rmse": dirichlet_rmse,
        "exact_center_robin": float(u_exact[0]),
        "estimated_center_robin_1024": float(res["mean"][0]),
    }


def test_russian_roulette_ablation(device: str = "cuda:0") -> dict:
    """Test 2 (Paper Fig. 3): Compare average steps/walk & RMSE with/without Russian roulette across mu."""
    verts, tris = make_icosphere(radius=1.0, subdivisions=3)
    q_pts = np.array([[0.0, 0.0, 0.0], [0.3, 0.2, -0.1], [-0.4, 0.1, 0.3], [0.1, -0.5, 0.2]], dtype=np.float32)
    # Broadcast to 64 points for stable statistics
    rng = np.random.default_rng(7)
    q_pts = rng.uniform(-0.45, 0.45, size=(64, 3)).astype(np.float32)

    t_env = 300.0
    f0 = 30.0
    rows = []
    for mu_val in (0.15, 0.5, 1.5, 5.0):
        snch = RobinSNCH(verts, tris, mu=mu_val, device=device)
        solver = RobinWoStSolver(snch, tri_h=-mu_val * t_env, uniform_source=f0, epsilon=1.0e-3)
        r2 = np.sum(q_pts**2, axis=1)
        u_exact = t_env + (f0 / 6.0) * (1.0 - r2) + f0 / (3.0 * mu_val)

        res_rr = solver.solve(q_pts, n_walks=256, max_steps=1024, use_russian_roulette=True, seed=21)
        res_no = solver.solve(q_pts, n_walks=256, max_steps=1024, use_russian_roulette=False, seed=21)
        rows.append(
            {
                "mu": mu_val,
                "steps_with_rr": float(np.mean(res_rr["avg_steps"])),
                "steps_without_rr": float(np.mean(res_no["avg_steps"])),
                "rmse_with_rr": float(np.sqrt(np.mean((res_rr["mean"] - u_exact) ** 2))),
                "rmse_without_rr": float(np.sqrt(np.mean((res_no["mean"] - u_exact) ** 2))),
                "speedup_steps": float(np.mean(res_no["avg_steps"]) / max(np.mean(res_rr["avg_steps"]), 1e-6)),
            }
        )
    return {"ablation": rows}


def test_epsilon_sensitivity(device: str = "cuda:0") -> dict:
    """Test 3 (Paper Fig. 11): Sensitivity to epsilon-shell size {1e-1, 1e-2, 1e-4}."""
    verts, tris = make_icosphere(radius=1.0, subdivisions=3)
    rng = np.random.default_rng(11)
    q_pts = rng.uniform(-0.45, 0.45, size=(64, 3)).astype(np.float32)
    mu_val = 1.5
    t_env = 300.0
    f0 = 30.0
    r2 = np.sum(q_pts**2, axis=1)
    u_exact = t_env + (f0 / 6.0) * (1.0 - r2) + f0 / (3.0 * mu_val)

    snch = RobinSNCH(verts, tris, mu=mu_val, device=device)
    rows = []
    for eps in (1.0e-1, 1.0e-2, 1.0e-4):
        solver = RobinWoStSolver(snch, tri_h=-mu_val * t_env, uniform_source=f0, epsilon=eps)
        t0 = time.perf_counter()
        res = solver.solve(q_pts, n_walks=512, max_steps=1024, use_russian_roulette=True, seed=33)
        dt = time.perf_counter() - t0
        rmse = float(np.sqrt(np.mean((res["mean"] - u_exact) ** 2)))
        rows.append(
            {
                "epsilon": eps,
                "rmse": rmse,
                "avg_steps": float(np.mean(res["avg_steps"])),
                "time_s": dt,
            }
        )
    return {"epsilon_sensitivity": rows}


def test_variance_reduction_bvc_reverse(device: str = "cuda:0") -> dict:
    """Test 4 (Paper Section 6 / Fig. 10): Base WoSt vs BVC vs Reverse WoSt on Robin sphere."""
    verts, tris = make_icosphere(radius=1.0, subdivisions=3)
    # Spatially varying harmonic test: u(x) = 300 + 40 * x_0 (Laplace: f = 0)
    # On unit sphere: n = z, du/dn_in = -40 * z_0
    # So h(z) = du/dn_in - mu * u(z) = -40*z_0 - mu*(300 + 40*z_0)
    mu_val = 1.0
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    cent = (v0 + v1 + v2) / 3.0
    tri_h = (-40.0 * cent[:, 0] - mu_val * (300.0 + 40.0 * cent[:, 0])).astype(np.float32)

    snch = RobinSNCH(verts, tris, mu=mu_val, device=device)
    solver = RobinWoStSolver(snch, tri_h=tri_h, uniform_source=0.0, epsilon=1.0e-3)

    rng = np.random.default_rng(19)
    q_pts = rng.uniform(-0.4, 0.4, size=(128, 3)).astype(np.float32)
    u_exact = 300.0 + 40.0 * q_pts[:, 0]

    t0 = time.perf_counter()
    res_base = solver.solve(q_pts, n_walks=64, max_steps=512, seed=5)
    t_base = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_bvc = solver.solve_bvc(q_pts, n_cache_points=1024, walks_per_cache=128, seed=5)
    t_bvc = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_rev = solver.solve_reverse(q_pts, n_reverse_walks=8192, max_steps=256, seed=5)
    t_rev = time.perf_counter() - t0

    return {
        "base_wost": {
            "rmse": float(np.sqrt(np.mean((res_base["mean"] - u_exact) ** 2))),
            "time_s": t_base,
        },
        "bvc": {
            "rmse": float(np.sqrt(np.mean((res_bvc["mean"] - u_exact) ** 2))),
            "time_s": t_bvc,
        },
        "reverse_wost": {
            "rmse": float(np.sqrt(np.mean((res_rev - u_exact) ** 2))),
            "time_s": t_rev,
        },
    }


def test_snch_scaling(device: str = "cuda:0") -> dict:
    """Test 5: Verify sublinear SNCH query scaling as mesh triangle count grows."""
    rng = np.random.default_rng(23)
    q_pts = rng.uniform(-0.45, 0.45, size=(512, 3)).astype(np.float32)
    rows = []
    for subdiv in (2, 3, 4, 5):
        verts, tris = make_icosphere(radius=1.0, subdivisions=subdiv)
        t_build = time.perf_counter()
        snch = RobinSNCH(verts, tris, mu=1.5, device=device)
        dt_build = time.perf_counter() - t_build
        solver = RobinWoStSolver(snch, tri_h=-450.0, uniform_source=10.0, epsilon=1.0e-3)
        # Warmup
        solver.solve(q_pts[:16], n_walks=8, max_steps=128, seed=1)
        t_run = time.perf_counter()
        res = solver.solve(q_pts, n_walks=64, max_steps=256, seed=2)
        dt_run = time.perf_counter() - t_run
        rows.append(
            {
                "triangles": len(tris),
                "snch_nodes": len(snch.node_bmin_np),
                "build_s": dt_build,
                "solve_s": dt_run,
                "avg_steps": float(np.mean(res["avg_steps"])),
            }
        )
    return {"snch_scaling": rows}


def test_decomposed_subdomains_robin(device: str = "cuda:0") -> dict:
    """Test 6 (SIGGRAPH 2026 Walk on Decomposed Subdomains + Robin):
    Verify partition-of-unity (constant field exactness), O(1/T) spatial convergence,
    and sub-millisecond deterministic online re-solve on a 3D Robin sphere.
    """
    verts, tris = make_icosphere(radius=1.0, subdivisions=3)
    mu_val = 1.2
    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    cent = (v0 + v1 + v2) / 3.0
    # Harmonic exact solution: u(x) = 300 + 40 * x_0 => on unit sphere du/dn_in = -40 * z_0
    tri_h_harmonic = (-40.0 * cent[:, 0] - mu_val * (300.0 + 40.0 * cent[:, 0])).astype(np.float32)
    tri_h_const = np.full(len(tris), -mu_val * 300.0, dtype=np.float32)
    u_exact_tri = 300.0 + 40.0 * cent[:, 0]

    snch = RobinSNCH(verts, tris, mu=mu_val, device=device)
    rows = []
    for g_res in (6, 10, 14):
        decomp = DecomposedRobinSolver(
            snch,
            grid_res=g_res,
            samples_per_interface=384,
            samples_per_triangle=128,
            cache_dir=None,
            seed=55,
        )
        t_const, _ = decomp.solve_online(tri_h_const)
        const_rmse = float(np.sqrt(np.mean((t_const - 300.0) ** 2)))

        t_harm, _ = decomp.solve_online(tri_h_harmonic)
        harm_rmse = float(np.sqrt(np.mean((t_harm - u_exact_tri) ** 2)))
        rows.append(
            {
                "grid_res": g_res,
                "active_voxels": decomp.active_voxels,
                "interfaces": decomp.n_interfaces,
                "precompute_s": decomp.precompute_seconds,
                "lu_factor_s": decomp.lu_seconds,
                "online_solve_ms": decomp.last_solve_ms,
                "constant_field_rmse_K": const_rmse,
                "harmonic_robin_rmse_K": harm_rmse,
            }
        )
    return {"decomposed_subdomains": rows}


def run_all_benchmarks(out_dir: str | Path, device: str = "cuda:0") -> dict:
    wp.init()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "device": str(wp.get_device(device)),
        "test1_analytic": test_analytic_convergence(device=device),
        "test2_russian_roulette": test_russian_roulette_ablation(device=device),
        "test3_epsilon_sensitivity": test_epsilon_sensitivity(device=device),
        "test4_variance_reduction": test_variance_reduction_bvc_reverse(device=device),
        "test5_snch_scaling": test_snch_scaling(device=device),
        "test6_decomposed_subdomains": test_decomposed_subdomains_robin(device=device),
    }
    report_path = out_dir / "benchmark_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
