# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Homogeneous triangle-mesh thermal diffusion using Robin walk on stars.

Backward Euler turns rho*c*dT/dt = k*Delta(T)+Q into a screened Poisson
problem. Each walk terminates either on a Robin boundary or at a volume
sample of the previous temperature. The cached walk endpoints form a sparse
Monte Carlo resolvent, NOT a relaxation towards a precomputed steady field.

Nonlinear radiation uses a relaxed boundary fixed point. A constant Robin
majorant is only a sampling preconditioner: its residual source retains the
complete Stefan-Boltzmann fourth power at every nonlinear iteration.

Temporal accuracy is first order. Previous temperatures are interpolated from
an unstructured query cache, with visibility tests to prevent interpolation
across vacuum gaps. This interpolation, epsilon offsets, contact regularization
and Monte Carlo error must be refined separately.
"""

import hashlib
import json
import os
import time
from collections import deque
from pathlib import Path

import numpy as np
import warp as wp

from .rover_asset import WHEEL_NAMES
from .thermal_friction import FRICTION_SECTORS, FrictionSurface
from .thermal_guiding import fit_guides, guided_direction, vmf_ratio
from .thermal_mesh_geometry import MeshDomain, mesh_star_radius, safely_inside, triangle_ray
from .thermal_neural_guiding import NeuralGuide
from .thermal_neural_guiding_warp import WarpNeuralGuide, count_finished


@wp.func
def screened_ratios(kappa: float, radius: float, travel: float):
    z = kappa * radius
    denominator = 1.0 - wp.exp(-2.0 * z)
    left = wp.exp(-kappa * travel)
    right = wp.exp(-kappa * (2.0 * radius - travel))
    sine = (left - right) / denominator
    cosine = (left + right) / denominator
    return wp.vec2(sine, cosine)


@wp.func
def volume_probability(kappa: float, radius: float, travel: float):
    if kappa * radius < 0.03:
        # 1-P has catastrophic cancellation near the Laplace limit.
        return kappa * kappa * (0.5 * travel * travel - travel * travel * travel / (3.0 * radius))
    ratios = screened_ratios(kappa, radius, travel)
    return wp.clamp(1.0 - ratios[0] - kappa * travel * ratios[1], 0.0, 1.0)


@wp.func
def source_at(
    x: wp.vec3,
    meshes: wp.array[wp.uint64],
    low: wp.array[wp.vec3],
    high: wp.array[wp.vec3],
):
    result = int(-1)
    for slot in range(meshes.shape[0]):
        a, b = low[slot], high[slot]
        if x[0] >= a[0] and x[0] <= b[0] and x[1] >= a[1] and x[1] <= b[1] and x[2] >= a[2] and x[2] <= b[2]:
            hit = wp.mesh_query_point_sign_parity(meshes[slot], x, 2.0)
            if hit.result and hit.sign < 0.0:
                result = slot
    return result


@wp.kernel
def initialize_mesh_paths(
    queries: wp.array[wp.vec3],
    samples: int,
    seed: int,
    positions: wp.array[wp.vec3],
    rng: wp.array[wp.uint32],
):
    i = wp.tid()
    positions[i] = queries[i // samples]
    rng[i] = wp.rand_init(seed, i)


@wp.func
def sphere_endpoint_padding(x: wp.vec3, radius: float):
    scale = wp.max(wp.abs(x[0]), wp.max(wp.abs(x[1]), wp.abs(x[2])))
    return 8.0 * 1.1920928955078125e-7 * (scale + radius)


@wp.func
def guarded_sphere_endpoint(x: wp.vec3, direction: wp.vec3, radius: float, padding: float):
    return x + wp.max(0.0, radius - padding) * direction


@wp.kernel
def advance_mesh_paths(
    mesh: wp.uint64,
    normals: wp.array[wp.vec3],
    adjacent: wp.array2d[int],
    diameter: float,
    epsilon: float,
    mu: float,
    kappa: float,
    conductivity: float,
    sun: wp.vec3,
    source_meshes: wp.array[wp.uint64],
    source_low: wp.array[wp.vec3],
    source_high: wp.array[wp.vec3],
    source_volumes: wp.array[float],
    steps: int,
    samples: int,
    guide_lobes: wp.array[wp.vec4],
    guide_fractions: wp.array[float],
    neural_directions: wp.array[wp.vec3],
    neural_ratios: wp.array[float],
    first_directions: wp.array[wp.vec3],
    likelihoods: wp.array[float],
    positions: wp.array[wp.vec3],
    rngs: wp.array[wp.uint32],
    kinds: wp.array[int],
    solar: wp.array[float],
    motor: wp.array[wp.vec4],
    faults: wp.array[int],
    regularizations: wp.array[int],
):
    i = wp.tid()
    if kinds[i] != -1:
        return
    rng = rngs[i]
    x = positions[i]
    response = motor[i]
    for _ in range(steps):
        for _correction in range(6):
            near = wp.mesh_query_point_no_sign(mesh, x, diameter)
            if near.result:
                point = wp.mesh_eval_position(mesh, near.face, near.u, near.v)
                offset = wp.length(x - point)
                exterior = wp.dot(x - point, normals[near.face]) > 0.0
                candidate = x
                if exterior and offset < epsilon * 4.0:
                    candidate = point - epsilon * normals[near.face]
                elif offset < epsilon * 0.25:
                    candidate = x - epsilon * normals[near.face]
                else:
                    break
                if safely_inside(mesh, candidate, diameter, epsilon):
                    x = candidate
                else:
                    break
        nearest = wp.mesh_query_point_no_sign(mesh, x, diameter)
        if not nearest.result:
            kinds[i] = -2
            wp.atomic_add(faults, 0, 1)
            break
        closest = wp.mesh_eval_position(mesh, nearest.face, nearest.u, nearest.v)
        distance = wp.max(wp.length(x - closest), epsilon * 0.01)
        initial = wp.min(diameter, wp.max(distance * 1.01, wp.sqrt(6.70 * distance / mu)))
        if kappa > 0.0:
            initial = wp.min(initial, wp.max(distance * 1.01, 4.0 / kappa))
        radius = mesh_star_radius(mesh, normals, adjacent, x, initial, mu, epsilon)
        first = wp.length_sq(first_directions[i]) == 0.0
        direction = wp.vec3(0.0)
        if neural_directions.shape[0] > 0:
            direction = neural_directions[i]
        elif first:
            direction, rng = guided_direction(rng, guide_lobes[i // samples], guide_fractions[i // samples])
        else:
            direction = wp.sample_unit_sphere_surface(rng)
        # Search a few float32 ulps beyond the sphere. A surface just beyond
        # the exact endpoint can be crossed when the endpoint rounds to vec3.
        padding = sphere_endpoint_padding(x, radius)
        hit = triangle_ray(mesh, x, direction, radius + padding)
        near_endpoint = hit.result and hit.t >= radius
        if near_endpoint:
            hit.result = False
            hit.face = -1
        travel = radius
        normal = wp.vec3(0.0)
        if hit.result:
            travel = hit.t
            normal = normals[hit.face]
            if wp.dot(normal, direction) <= 0.0:
                # Float32 CSG slivers can report an entering, almost-zero hit
                # at a numerically on-surface origin. Relocate by at most
                # four epsilons to a certified interior point, then draw a
                # fresh direction. No path value is discarded or zero-filled.
                # A grazing ray may travel much farther than four epsilons
                # despite an origin only an epsilon outside a thin junction.
                repaired = bool(False)
                for attempt in range(33):
                    candidate = x - epsilon * normal
                    if attempt > 0:
                        z = 1.0 - 2.0 * (float(attempt) - 0.5) / 32.0
                        angle = float(attempt) * 2.39996323
                        radial = wp.sqrt(1.0 - z * z)
                        candidate = x + 4.0 * epsilon * wp.vec3(radial * wp.cos(angle), radial * wp.sin(angle), z)
                    if safely_inside(mesh, candidate, diameter, epsilon):
                        x = candidate
                        repaired = True
                        wp.atomic_add(regularizations, 0, 1)
                        break
                if not repaired:
                    # The entering face may be across a gap, so its normal
                    # is unsuitable for moving the origin into the solid.
                    near_normal = normals[nearest.face]
                    for attempt in range(6):
                        candidate = closest - epsilon * float(attempt + 1) * near_normal
                        if wp.length(candidate - x) <= 8.0 * epsilon:
                            if safely_inside(mesh, candidate, diameter, epsilon):
                                x = candidate
                                repaired = True
                                wp.atomic_add(regularizations, 0, 1)
                                break
                if repaired:
                    continue
        hit_point = x + travel * direction
        probability_volume = float(0.0)
        factor = float(0.0)
        if kappa > 0.0:
            probability_volume = volume_probability(kappa, radius, travel)
            if hit.result:
                ratio = float(1.0 - travel / radius)
                if kappa * radius >= 0.03:
                    ratio = screened_ratios(kappa, radius, travel)[0]
                factor = travel * ratio / wp.max(wp.dot(normal, direction), 1.0e-20)
        elif hit.result:
            factor = travel * (1.0 - travel / radius) / wp.max(wp.dot(normal, direction), 1.0e-20)
        absorption = mu * factor
        if absorption + probability_volume > 1.0001 or (hit.result and wp.dot(normal, direction) <= 0.0):
            # Do not hide an invalid nonconvex radius by clamping its weights.
            kinds[i] = -2
            fault_index = wp.atomic_add(faults, 0, 1)
            if fault_index == 0:
                wp.printf(
                    "Invalid mesh WoSt step: face=%d cos=%g absorption=%g volume=%g R=%g r=%g x=(%g,%g,%g)\n",
                    hit.face,
                    wp.dot(normal, direction),
                    absorption,
                    probability_volume,
                    radius,
                    travel,
                    x[0],
                    x[1],
                    x[2],
                )
            break
        absorption = wp.clamp(absorption, 0.0, 1.0 - probability_volume)
        if neural_ratios.shape[0] > 0:
            likelihoods[i] *= neural_ratios[i]
        if first:
            # Commit only after geometric repair: rejected zero-distance rays
            # must not consume the first-direction importance correction.
            first_directions[i] = direction
            fraction = guide_fractions[i // samples]
            if fraction > 0.0:
                lobe = guide_lobes[i // samples]
                ratio = vmf_ratio(direction, wp.vec3(lobe[0], lobe[1], lobe[2]), lobe[3])
                likelihoods[i] = 1.0 / (1.0 - fraction + fraction * ratio)
        event = wp.randf(rng)
        if kappa == 0.0 and source_meshes.shape[0] > 0:
            # Poisson source integral for steady mode, sampled along the same
            # visible star ray. Its radial density is r*(1-r/R).
            mass = 0.5 * travel * travel - travel * travel * travel / (3.0 * radius)
            target = wp.randf(rng) * mass
            lo, hi = float(0.0), travel
            for _iteration in range(16):
                mid = (lo + hi) * 0.5
                value = 0.5 * mid * mid - mid * mid * mid / (3.0 * radius)
                if value < target:
                    lo = mid
                else:
                    hi = mid
            point = x + 0.5 * (lo + hi) * direction
            slot = source_at(point, source_meshes, source_low, source_high)
            if slot >= 0:
                weight = float(1.0)
                if neural_ratios.shape[0] > 0:
                    weight = likelihoods[i]
                response[slot] += weight * mass / (conductivity * source_volumes[slot])
        if event < probability_volume:
            # Conditional Green radial CDF on [0, travel]; the ray segment is
            # inside the star, including for a nonconvex mesh with holes.
            target = wp.randf(rng) * probability_volume
            lo, hi = float(0.0), travel
            for _iteration in range(18):
                mid = (lo + hi) * 0.5
                if volume_probability(kappa, radius, mid) < target:
                    lo = mid
                else:
                    hi = mid
            x += 0.5 * (lo + hi) * direction
            kinds[i] = 0
            slot = source_at(x, source_meshes, source_low, source_high)
            if slot >= 0:
                response[slot] = 1.0 / (kappa * kappa * conductivity * source_volumes[slot])
            break
        elif event < probability_volume + absorption:
            kinds[i] = 1
            solar[i] = wp.max(0.0, wp.dot(normal, sun))
            if solar[i] > 0.0:
                shadow = wp.mesh_query_ray(mesh, hit_point + epsilon * normal, sun, diameter)
                if shadow.result:
                    solar[i] = 0.0
            x = hit_point
            break
        else:
            if hit.result:
                # A face-normal offset can cross a neighboring surface at a
                # thin seam. The incoming segment stays on the interior side.
                candidate = hit_point - epsilon * normal
                if not safely_inside(mesh, candidate, diameter, epsilon):
                    candidate = x
                    backoff = epsilon
                    for _attempt in range(8):
                        if backoff >= travel:
                            break
                        retry = x + (travel - backoff) * direction
                        if safely_inside(mesh, retry, diameter, epsilon):
                            candidate = retry
                            break
                        backoff *= 2.0
                    wp.atomic_add(regularizations, 0, 1)
                x = candidate
            elif near_endpoint:
                # This is still a sphere event. Keep its probability and
                # nudge only the stored continuation toward its origin.
                x = guarded_sphere_endpoint(x, direction, radius, padding)
            else:
                x = hit_point
    positions[i] = x
    motor[i] = response
    rngs[i] = rng


@wp.kernel
def cache_endpoint_neighbors(
    mesh: wp.uint64,
    grid: wp.uint64,
    queries: wp.array[wp.vec3],
    triangles: wp.array[int],
    endpoints: wp.array[wp.vec3],
    kinds: wp.array[int],
    surface_count: int,
    spacing: float,
    epsilon: float,
    diameter: float,
    neighbors: wp.array[wp.vec4i],
    weights: wp.array[wp.vec4],
    fallback: wp.array[int],
):
    i = wp.tid()
    if kinds[i] < 0:
        return
    x = endpoints[i]
    boundary = kinds[i] == 1
    if boundary:
        hit = wp.mesh_query_point_no_sign(mesh, x, diameter)
        a = wp.mesh_get_point(mesh, 3 * hit.face)
        b = wp.mesh_get_point(mesh, 3 * hit.face + 1)
        c = wp.mesh_get_point(mesh, 3 * hit.face + 2)
        normal = wp.normalize(wp.cross(wp.vec3d(b) - wp.vec3d(a), wp.vec3d(c) - wp.vec3d(a)))
        x -= epsilon * wp.vec3(normal)
    best = wp.vec4(1.0e20)
    indices = wp.vec4i(-1)
    radius = spacing * 0.75
    for _expansion in range(5):
        query = wp.hash_grid_query(grid, x, radius)
        index = int(0)
        while wp.hash_grid_query_next(query, index):
            if boundary and index >= surface_count:
                continue
            p = queries[index]
            distance = wp.length(p - x)
            if distance >= best[3] or distance > radius:
                continue
            duplicate = bool(False)
            for slot in range(4):
                if indices[slot] == index:
                    duplicate = True
            if duplicate:
                continue
            visible = bool(True)
            if distance > 4.0 * epsilon:
                crossing = triangle_ray(mesh, x, (p - x) / distance, distance - 2.0 * epsilon)
                visible = not crossing.result
            if visible:
                best[3] = distance
                indices[3] = index
                for slot in range(3, 0, -1):
                    if best[slot] < best[slot - 1]:
                        tmp = best[slot - 1]
                        best[slot - 1] = best[slot]
                        best[slot] = tmp
                        tmp_index = indices[slot - 1]
                        indices[slot - 1] = indices[slot]
                        indices[slot] = tmp_index
        if indices[3] >= 0:
            break
        radius *= 2.0
    values = wp.vec4(0.0)
    if indices[0] < 0:
        # Report the rare cache-coverage fallback; never interpolate through a
        # gap to a geometrically close but disconnected surface.
        hit = wp.mesh_query_point_no_sign(mesh, x, diameter)
        indices = wp.vec4i(triangles[3 * hit.face], triangles[3 * hit.face + 1], triangles[3 * hit.face + 2], 0)
        values = wp.vec4(hit.u, hit.v, 1.0 - hit.u - hit.v, 0.0)
        wp.atomic_add(fallback, 0, 1)
    else:
        total = float(0.0)
        for slot in range(4):
            if indices[slot] >= 0:
                values[slot] = 1.0 / wp.max(best[slot] * best[slot], epsilon * epsilon)
                total += values[slot]
            else:
                indices[slot] = 0
        values /= total
    neighbors[i] = indices
    weights[i] = values


@wp.kernel
def cache_friction_sectors(
    mesh: wp.uint64,
    diameter: float,
    positions: wp.array[wp.vec3],
    kinds: wp.array[int],
    face_sector: wp.array[int],
    sectors: wp.array[int],
    endpoint_faces: wp.array[int],
):
    i = wp.tid()
    sectors[i] = -1
    endpoint_faces[i] = -1
    if kinds[i] == 1:
        hit = wp.mesh_query_point_no_sign(mesh, positions[i], diameter)
        if hit.result:
            sectors[i] = face_sector[hit.face]
            endpoint_faces[i] = hit.face


@wp.kernel
def compute_face_solar(
    mesh: wp.uint64,
    points: wp.array[wp.vec3],
    triangles: wp.array[int],
    normals: wp.array[wp.vec3],
    diameter: float,
    epsilon: float,
    sun: wp.vec3,
    face_solar: wp.array[float],
):
    f = wp.tid()
    n = normals[f]
    ndotl = wp.max(0.0, wp.dot(n, sun))
    if ndotl > 0.0:
        p0 = points[triangles[3 * f]]
        p1 = points[triangles[3 * f + 1]]
        p2 = points[triangles[3 * f + 2]]
        centroid = (p0 + p1 + p2) * (1.0 / 3.0)
        shadow = wp.mesh_query_ray(mesh, centroid + epsilon * n, sun, diameter)
        if shadow.result:
            ndotl = 0.0
    face_solar[f] = ndotl


@wp.kernel
def update_endpoint_solar(
    kinds: wp.array[int],
    endpoint_faces: wp.array[int],
    face_solar: wp.array[float],
    solar: wp.array[float],
):
    i = wp.tid()
    f = endpoint_faces[i]
    if kinds[i] == 1 and f >= 0:
        solar[i] = face_solar[f]
    else:
        solar[i] = 0.0


@wp.kernel
def apply_mesh_operator(
    samples: int,
    likelihoods: wp.array[float],
    weighted_motor: bool,
    kinds: wp.array[int],
    neighbors: wp.array[wp.vec4i],
    weights: wp.array[wp.vec4],
    solar: wp.array[float],
    motor: wp.array[wp.vec4],
    previous: wp.array[float],
    boundary_proxy: wp.array[float],
    environment: float,
    solar_scale: float,
    radiation_over_h: float,
    nonlinear: bool,
    drive_power: wp.vec4,
    friction_sectors: wp.array[int],
    friction_over_h: wp.array[float],
    result: wp.array[float],
    error: wp.array[float],
):
    i = wp.tid()
    total, square = float(0.0), float(0.0)
    for sample in range(samples):
        path = i * samples + sample
        ids = neighbors[path]
        w = weights[path]
        # Accumulate temperature differences. This preserves uniform
        # equilibrium exactly and avoids cancellation in sub-kelvin errors.
        value = solar_scale * solar[path]
        sector = friction_sectors[path]
        if kinds[path] == 1 and sector >= 0:
            value += friction_over_h[sector]
        if nonlinear and kinds[path] == 1:
            temperature = float(0.0)
            for slot in range(4):
                temperature += w[slot] * boundary_proxy[ids[slot]]
            # Factored T^4-E^4 is stable near equilibrium. The reference
            # Robin term cancels at the fixed point; it is not a heat law.
            difference = temperature - environment
            radiation = (
                difference * (temperature + environment) * (temperature * temperature + environment * environment)
            )
            value += difference - radiation_over_h * radiation
        if kinds[path] == 0:
            value = float(0.0)
            for slot in range(4):
                value += w[slot] * (previous[ids[slot]] - environment)
        drive = wp.dot(motor[path], drive_power)
        if weighted_motor:
            value = value * likelihoods[path] + drive
        else:
            value = (value + drive) * likelihoods[path]
        total += value
        square += value * value
    mean = total / float(samples)
    result[i] = environment + mean
    error[i] = wp.sqrt(wp.max(0.0, square / float(samples) - mean * mean) / float(samples - 1))


@wp.kernel
def relax_boundary_proxy(proxy: wp.array[float], candidate: wp.array[float], relaxation: float):
    i = wp.tid()
    proxy[i] = (1.0 - relaxation) * proxy[i] + relaxation * candidate[i]


@wp.kernel
def sample_surface_field(
    mesh: wp.uint64,
    diameter: float,
    triangles: wp.array[int],
    field: wp.array[float],
    points: wp.array[wp.vec3],
    result: wp.array[float],
):
    i = wp.tid()
    hit = wp.mesh_query_point_no_sign(mesh, points[i], diameter)
    if hit.result:
        a, b, c = triangles[3 * hit.face], triangles[3 * hit.face + 1], triangles[3 * hit.face + 2]
        result[i] = hit.u * field[a] + hit.v * field[b] + (1.0 - hit.u - hit.v) * field[c]


class MeshThermalWoSt:
    """Solve heat on an actual triangle boundary with cached WoSt walks."""

    is_triangle_mesh = True

    def __init__(self, points, triangles, settings, device=None, parts=(), metadata=None):
        self.device = wp.get_device(device)
        self.samples = int(settings.get("mesh_wost_samples", 32))
        self.guiding = settings.get("mesh_guiding", "off")
        if self.guiding not in ("off", "pilot", "neural") or (self.guiding != "off" and self.samples < 16):
            raise ValueError("Mesh guiding must be off/pilot/neural; guiding needs >=16 samples")
        self.guide_trained = self.guiding == "off"
        self.neural_guide = None
        self.gpu_neural = self.guiding == "neural" and self.device.is_cuda
        self.seed = int(settings.get("mesh_seed", 941))
        self.guiding_active_fraction = 0.0
        self.mode = settings.get("solar_temperature_mode", "transient")
        self.radiation_mode = settings.get("mesh_radiation", "nonlinear")
        self.radiation_bound = float(settings.get("mesh_radiation_temperature_bound", 600.0))
        self.nonlinear_tolerance = float(settings.get("mesh_radiation_tolerance", 0.001))
        self.nonlinear_max_iterations = int(settings.get("mesh_radiation_max_iterations", 256))
        self.nonlinear_relaxation = float(settings.get("mesh_radiation_relaxation", 1.0))
        if self.radiation_mode not in ("nonlinear", "linear"):
            raise ValueError("Mesh radiation must be nonlinear or linear")
        if (
            not np.isfinite([self.radiation_bound, self.nonlinear_tolerance, self.nonlinear_relaxation]).all()
            or self.radiation_bound <= 0
            or self.nonlinear_tolerance < 1e-4
            or self.nonlinear_max_iterations < 1
            or not 0 < self.nonlinear_relaxation <= 1
        ):
            raise ValueError("Invalid nonlinear radiation bound, tolerance (>=1e-4 K), iteration limit or relaxation")
        self.nonlinear_iterations = 0
        self.nonlinear_defect = 0.0
        self.time_step = float(settings.get("mesh_thermal_dt", 5.0))
        self.conductivity = float(settings.get("mesh_conductivity", 20.0))
        self.density = float(settings.get("mesh_density", 2700.0))
        self.specific_heat = float(settings.get("mesh_specific_heat", 900.0))
        epsilon = float(settings.get("mesh_epsilon", 1e-5))
        spacing = float(settings.get("mesh_cache_spacing", 0.06))
        parameters = [self.time_step, self.conductivity, self.density, self.specific_heat, epsilon, spacing]
        if self.samples < 2 or not np.isfinite(parameters).all() or min(parameters) <= 0:
            raise ValueError("Mesh WoSt samples must be >=2 and physical/numerical parameters must be positive")
        if self.mode not in ("transient", "steady"):
            raise ValueError("Mesh temperature mode must be transient or steady")
        self.domain = MeshDomain(
            points, triangles, self.device, epsilon, spacing, int(settings.get("mesh_interior_queries", 2048))
        )
        self.metadata = metadata or {}
        self.flux = float(settings.get("solar_flux", 1361.0))
        self.initial = float(settings.get("initial_temperature", 293.15))
        sky, ground = settings.get("sky_temperature", 288.15), settings.get("ground_temperature", 288.15)
        self.environment = float((0.5 * (sky**4 + ground**4)) ** 0.25)
        emissivity, alpha = settings.get("wheel_emissivity", 0.8), settings.get("wheel_absorptivity", 0.2)
        if (
            not np.isfinite([self.initial, sky, ground, emissivity, alpha, self.flux]).all()
            or min(self.initial, sky, ground) <= 0
            or not 0 < emissivity <= 1
            or not 0 <= alpha <= 1
            or self.flux < 0
        ):
            raise ValueError(
                "Radiation needs positive finite temperatures, emissivity in (0,1], absorptivity in [0,1] and nonnegative flux"
            )
        sigma = 5.670374419e-8
        self.emission_coefficient = float(emissivity * sigma)
        reference = (self.environment**4 + alpha * self.flux / (emissivity * sigma)) ** 0.25
        self.h = emissivity * sigma * (reference + self.environment) * (reference**2 + self.environment**2)
        if self.radiation_mode == "nonlinear":
            if max(self.initial, self.environment, reference) > self.radiation_bound:
                raise ValueError(
                    "Increase --mesh-radiation-temperature-bound above initial/environment/solar equilibrium"
                )
            # d(eps*sigma*T^4)/dT <= H on the declared temperature interval.
            # This bounds the residual derivative without changing the PDE.
            self.h = 4.0 * self.emission_coefficient * self.radiation_bound**3
        self.solar_scale = alpha * self.flux / self.h
        elevation = np.deg2rad(settings.get("sun_elevation", 45.0))
        azimuth = np.deg2rad(settings.get("sun_azimuth", 0.0))
        self.sun = np.array(
            [np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)]
        )
        self.kappa = (
            0.0
            if self.mode == "steady"
            else np.sqrt(self.density * self.specific_heat / (self.conductivity * self.time_step))
        )
        self.sources = []
        self.source_volumes = []
        lows, highs = [], []
        if settings.get("mesh_drive_heat", True):
            for name in WHEEL_NAMES:
                selected = [p for p in parts if p[0] == name.replace("wheel-", "axle-spindle-")]
                if not selected:
                    continue
                vertices, faces, offset = [], [], 0
                for _, p, f, _ in selected:
                    vertices.extend(p)
                    faces.extend(f.reshape(-1, 3) + offset)
                    offset += len(p)
                p, f = np.asarray(vertices), np.asarray(faces)
                cross = np.cross(p[f[:, 1]].astype(float) - p[f[:, 0]], p[f[:, 2]].astype(float) - p[f[:, 0]])
                volume = np.einsum("ij,ij->i", p[f[:, 0]], cross).sum() / 6.0
                if volume < 0:
                    f = f[:, ::-1]
                if not np.isfinite(volume) or abs(volume) < 1e-12:
                    raise ValueError("Drive source mesh must enclose a positive finite volume")
                self.sources.append(
                    wp.Mesh(
                        points=wp.array(p, dtype=wp.vec3, device=self.device),
                        indices=wp.array(f.ravel(), dtype=int, device=self.device),
                    )
                )
                self.source_volumes.append(abs(volume))
                lows.append(p.min(axis=0))
                highs.append(p.max(axis=0))
        if len(self.sources) not in (0, 4) or (
            parts and settings.get("mesh_drive_heat", True) and len(self.sources) != 4
        ):
            raise ValueError("Expected four actual axle-spindle meshes for drive heat deposition")
        self.source_ids = wp.array([m.id for m in self.sources], dtype=wp.uint64, device=self.device)
        self.source_low = wp.array(lows, dtype=wp.vec3, device=self.device)
        self.source_high = wp.array(highs, dtype=wp.vec3, device=self.device)
        self.source_volume_device = wp.array(self.source_volumes, dtype=float, device=self.device)
        n = len(self.domain.queries_host)
        count = n * self.samples
        self.guide_lobes = wp.zeros(n, dtype=wp.vec4, device=self.device)
        self.guide_fractions = wp.zeros(n, dtype=float, device=self.device)
        self.finished_count = wp.zeros(1024 if self.gpu_neural else 0, dtype=int, device=self.device)
        self.neural_directions = wp.empty(0, dtype=wp.vec3, device=self.device)
        self.neural_ratios = wp.empty(0, dtype=float, device=self.device)
        self.first_directions = wp.zeros(count, dtype=wp.vec3, device=self.device)
        self.likelihoods = wp.full(count, 1.0, dtype=float, device=self.device)
        self.positions = wp.empty(count, dtype=wp.vec3, device=self.device)
        self.rng = wp.empty(count, dtype=wp.uint32, device=self.device)
        self.kinds = wp.full(count, -1, dtype=int, device=self.device)
        self.solar = wp.zeros(count, dtype=float, device=self.device)
        self.motor = wp.zeros(count, dtype=wp.vec4, device=self.device)
        self.neighbors = wp.zeros(count, dtype=wp.vec4i, device=self.device)
        self.weights = wp.zeros(count, dtype=wp.vec4, device=self.device)
        self.faults = wp.zeros(1, dtype=int, device=self.device)
        self.regularizations = wp.zeros(1, dtype=int, device=self.device)
        self.fallbacks = wp.zeros(1, dtype=int, device=self.device)
        self.field = wp.full(n, self.initial, dtype=float, device=self.device)
        self.next_field = wp.empty(n, dtype=float, device=self.device)
        self.boundary_proxy = wp.empty(n, dtype=float, device=self.device)
        self.sampling_error = wp.zeros(n, dtype=float, device=self.device)
        wp.launch(
            initialize_mesh_paths,
            count,
            inputs=[self.domain.queries, self.samples, self.seed, self.positions, self.rng],
            device=self.device,
        )
        self.ready, self.progress, self.launches = False, 0.0, 0
        self.transient_time, self.pending_time = 0.0, 0.0
        self.thermal_events = deque()
        self.field_version = 0
        self.drive_power = np.zeros(4)
        self.friction_surface = FrictionSurface(self.domain.points, self.domain.triangles, parts)
        self.friction_power = np.zeros((4, FRICTION_SECTORS))
        self.friction_energy = np.zeros((4, FRICTION_SECTORS))
        self.friction_sectors = wp.full(count, -1, dtype=int, device=self.device)
        self.endpoint_faces = wp.full(count, -1, dtype=int, device=self.device)
        self.face_solar = wp.zeros(len(self.domain.triangles), dtype=float, device=self.device)
        self._solar_baked_sun = self.sun.copy()
        self.friction_face_sectors = wp.array(self.friction_surface.face_sector, dtype=int, device=self.device)
        self.friction_over_h = wp.zeros(4 * FRICTION_SECTORS, dtype=float, device=self.device)
        self.temperatures = self.field.numpy()
        self.transient_temperatures = self.temperatures.copy()
        self.error = np.zeros(n)
        self.color_limits = (self.initial - 20, self.initial + 20)
        self._cache_key = None
        self._cache_path = None
        cache_dir = settings.get("mesh_cache_dir")
        if cache_dir:
            key_payload = {
                "version": "wost_mesh_cache_v2",
                "source_sha256": (metadata or {}).get("source_sha256", ""),
                "queries": int(n),
                "spacing": float(self.domain.spacing),
                "epsilon": float(self.domain.epsilon),
                "interior_queries": int(settings.get("mesh_interior_queries", 2048)),
                "samples": int(self.samples),
                "seed": int(self.seed),
                "guiding": str(self.guiding),
                "mode": str(self.mode),
                "conductivity": float(self.conductivity),
                "density": float(self.density),
                "specific_heat": float(self.specific_heat),
                "time_step": float(self.time_step),
                "radiation_mode": str(self.radiation_mode),
                "radiation_bound": float(self.radiation_bound),
                "h": float(self.h),
                "environment": float(self.environment),
                "emissivity": float(emissivity),
                "absorptivity": float(alpha),
                "flux": float(self.flux),
                "drive_sources": bool(self.sources),
            }
            if self.guiding != "off":
                key_payload["sun"] = [round(float(v), 6) for v in self.sun]
            self._cache_key = json.dumps(key_payload, sort_keys=True)
            digest = hashlib.sha256(self._cache_key.encode("utf-8")).hexdigest()[:16]
            self._cache_path = Path(cache_dir) / f"wost_mesh_{digest}.npz"
            self._try_load_cache()

    @classmethod
    def from_model(cls, model, settings, device=None, parts=()):
        """Load the verified calculation boundary matching the visual GLB hash."""
        model = Path(model)
        path = model.with_name("thermal_boundary.npz")
        if not path.is_file():
            raise ValueError(f"Missing {path}; run tools/prepare_rover_thermal_mesh.py in Blender")
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"]))
            if metadata["source_sha256"] != hashlib.sha256(model.read_bytes()).hexdigest():
                raise ValueError("Thermal boundary does not match this GLB; regenerate it with Blender")
            return cls(data["points"], data["triangles"], settings, device, parts, metadata)

    def advance(self, steps=32):
        """Advance all pending paths; never replace unfinished walks with zeros."""
        if self.ready:
            return
        d = self.domain
        if self.neural_guide is not None:
            steps = 1
            if self.gpu_neural:
                self.neural_guide.sample(
                    self.positions, self.kinds, self.rng, self.neural_directions, self.neural_ratios
                )
            else:
                active = np.flatnonzero(self.kinds.numpy() == -1)
                points = self.positions.numpy()
                directions = np.zeros_like(points)
                ratios = np.ones(len(points), dtype=np.float32)
                for start in range(0, len(active), 16384):
                    batch = active[start : start + 16384]
                    directions[batch], ratios[batch] = self.neural_guide.sample(points[batch])
                self.neural_directions.assign(directions)
                self.neural_ratios.assign(ratios)
        wp.launch(
            advance_mesh_paths,
            self.positions.size,
            inputs=[
                d.mesh.id,
                d.normals,
                d.adjacent,
                d.diameter,
                d.epsilon,
                self.h / self.conductivity,
                float(self.kappa),
                self.conductivity,
                wp.vec3(*self.sun),
                self.source_ids,
                self.source_low,
                self.source_high,
                self.source_volume_device,
                steps,
                self.samples,
                self.guide_lobes,
                self.guide_fractions,
                self.neural_directions,
                self.neural_ratios,
                self.first_directions,
                self.likelihoods,
                self.positions,
                self.rng,
                self.kinds,
                self.solar,
                self.motor,
                self.faults,
                self.regularizations,
            ],
            device=self.device,
        )
        self.launches += 1
        if self.launches % 4:
            return
        faults = int(self.faults.numpy()[0])
        if faults:
            raise RuntimeError(f"{faults} invalid mesh WoSt steps: inspect mesh winding, epsilon and silhouette radius")
        if self.gpu_neural:
            self.finished_count.zero_()
            wp.launch(count_finished, self.kinds.size, inputs=[self.kinds, self.finished_count], device=self.device)
            self.progress = int(self.finished_count.numpy().sum()) / self.kinds.size
        else:
            self.progress = float(np.mean(self.kinds.numpy() >= 0))
        if self.progress < 1.0:
            return
        if not self.guide_trained:
            self._train_guides()
            return
        wp.launch(
            cache_endpoint_neighbors,
            self.positions.size,
            inputs=[
                d.mesh.id,
                d.grid.id,
                d.queries,
                d.mesh.indices,
                self.positions,
                self.kinds,
                d.interior_start,
                d.spacing,
                d.epsilon,
                d.diameter,
                self.neighbors,
                self.weights,
                self.fallbacks,
            ],
            device=self.device,
        )
        wp.launch(
            cache_friction_sectors,
            self.positions.size,
            inputs=[
                d.mesh.id,
                d.diameter,
                self.positions,
                self.kinds,
                self.friction_face_sectors,
                self.friction_sectors,
                self.endpoint_faces,
            ],
            device=self.device,
        )
        self._solar_baked_sun = self.sun.copy()
        self.ready = True
        self._save_cache()
        if self.mode == "steady":
            self._apply()

    def _recompute_solar_from_faces(self, sun_dir) -> None:
        d = self.domain
        sun_vec = wp.vec3(float(sun_dir[0]), float(sun_dir[1]), float(sun_dir[2]))
        wp.launch(
            compute_face_solar,
            len(d.triangles),
            inputs=[
                d.mesh.id,
                d.mesh.points,
                d.mesh.indices,
                d.normals,
                d.diameter,
                d.epsilon,
                sun_vec,
                self.face_solar,
            ],
            device=self.device,
        )
        wp.launch(
            update_endpoint_solar,
            self.kinds.size,
            inputs=[self.kinds, self.endpoint_faces, self.face_solar, self.solar],
            device=self.device,
        )
        self._solar_baked_sun = np.asarray(sun_dir, dtype=float).copy()

    def set_sun_direction(self, sun_local) -> None:
        """Update sun direction in the rover's local material frame with live self-shadowing."""
        vec = np.asarray(sun_local, dtype=float).reshape(3)
        norm = float(np.linalg.norm(vec))
        if not np.isfinite(norm) or norm < 1e-8:
            return
        sun_unit = vec / norm
        self.sun = sun_unit
        if not self.ready:
            return
        if 1.0 - float(np.dot(sun_unit, self._solar_baked_sun)) > 1.0e-4:
            self._recompute_solar_from_faces(sun_unit)
            if self.mode == "steady":
                self._apply()

    def _try_load_cache(self) -> bool:
        if self._cache_path is None or not self._cache_path.is_file():
            return False
        t0 = time.perf_counter()
        try:
            with np.load(self._cache_path, allow_pickle=False) as data:
                if str(data["cache_key"]) != self._cache_key:
                    return False
                expected = self.positions.size
                if len(data["kinds"]) != expected or "endpoint_faces" not in data:
                    return False
                self.likelihoods.assign(data["likelihoods"])
                self.kinds.assign(data["kinds"])
                self.neighbors.assign(data["neighbors"])
                self.weights.assign(data["weights"])
                self.solar.assign(data["solar"])
                self.motor.assign(data["motor"])
                self.friction_sectors.assign(data["friction_sectors"])
                self.endpoint_faces.assign(data["endpoint_faces"])
                self.regularizations.assign(data["regularizations"])
                self.fallbacks.assign(data["fallbacks"])
        except Exception as exc:
            print(f"Ignoring invalid WoSt disk cache {self._cache_path.name}: {exc}", flush=True)
            return False
        self.ready = True
        self.progress = 1.0
        self.guide_trained = True
        self._recompute_solar_from_faces(self.sun)
        if self.mode == "steady":
            self._apply()
        print(
            f"Loaded WoSt walk cache from {self._cache_path} in {time.perf_counter() - t0:.2f} s",
            flush=True,
        )
        return True

    def _save_cache(self) -> None:
        if self._cache_path is None or self._cache_key is None:
            return
        t0 = time.perf_counter()
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._cache_path.with_name(f"{self._cache_path.stem}_{os.getpid()}.tmp.npz")
        try:
            np.savez(
                tmp_path,
                cache_key=np.array(self._cache_key),
                likelihoods=self.likelihoods.numpy(),
                kinds=self.kinds.numpy(),
                neighbors=self.neighbors.numpy(),
                weights=self.weights.numpy(),
                solar=self.solar.numpy(),
                motor=self.motor.numpy(),
                friction_sectors=self.friction_sectors.numpy(),
                endpoint_faces=self.endpoint_faces.numpy(),
                regularizations=self.regularizations.numpy(),
                fallbacks=self.fallbacks.numpy(),
            )
            os.replace(tmp_path, self._cache_path)
            print(
                f"Saved WoSt walk cache to {self._cache_path} in {time.perf_counter() - t0:.2f} s",
                flush=True,
            )
        except Exception as exc:
            print(f"Warning: failed to save WoSt disk cache {self._cache_path}: {exc}", flush=True)
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def _train_guides(self):
        """Discard pilot walks after fitting; rebuild independent production paths."""
        if self.gpu_neural:
            guide = WarpNeuralGuide(self.domain.queries_host, self.seed + 7919, self.device)
            if guide.train(
                self.domain.queries,
                self.first_directions,
                self.kinds,
                self.solar,
                self.motor,
                self.samples,
                self.solar_scale,
                abs(self.initial - self.environment),
            ):
                self._activate_neural_guide(guide)
        else:
            kinds = self.kinds.numpy()
            # Source-independent boundary floor preserves interest in future
            # friction/Robin sources. Motor proxy assumes one watt per spindle.
            scores = self.solar_scale * self.solar.numpy()
            scores += (kinds == 0) * abs(self.initial - self.environment)
            scores += (kinds == 1) * 0.25
            scores += np.abs(self.motor.numpy()).sum(axis=1)
            directions = self.first_directions.numpy().reshape(-1, self.samples, 3)
            scores = scores.reshape(-1, self.samples)
            if self.guiding == "neural":
                queries = self.domain.queries_host
                rng = np.random.default_rng(self.seed)
                count = min(scores.size, 65536)
                chosen = rng.choice(scores.size, count, replace=False)
                guide = NeuralGuide(queries, self.seed + 7919)
                if guide.train(
                    queries[chosen // self.samples], directions.reshape(-1, 3)[chosen], scores.ravel()[chosen]
                ):
                    self._activate_neural_guide(guide)
            else:
                lobes = np.empty((len(scores), 4), dtype=np.float32)
                fractions = np.empty(len(scores), dtype=np.float32)
                for start in range(0, len(scores), 1024):
                    batch = slice(start, start + 1024)
                    lobes[batch], fractions[batch] = fit_guides(directions[batch], scores[batch])
                self.guide_lobes.assign(lobes)
                self.guide_fractions.assign(fractions)
                self.guiding_active_fraction = float(np.mean(fractions > 0))
        self.guide_trained = True
        self.kinds.fill_(-1)
        self.solar.zero_()
        self.motor.zero_()
        self.first_directions.zero_()
        self.likelihoods.fill_(1.0)
        wp.launch(
            initialize_mesh_paths,
            self.positions.size,
            inputs=[self.domain.queries, self.samples, self.seed + 104729, self.positions, self.rng],
            device=self.device,
        )
        self.progress = 0.0
        print(f"Mesh WoSt guiding: trained direction proposal at {self.guiding_active_fraction:.1%} of queries")

    def _activate_neural_guide(self, guide):
        self.neural_guide = guide
        self.neural_directions = wp.empty(self.positions.size, dtype=wp.vec3, device=self.device)
        self.neural_ratios = wp.empty(self.positions.size, dtype=float, device=self.device)
        self.guiding_active_fraction = 1.0

    def _evaluate_operator(self, drive_power):
        wp.launch(
            apply_mesh_operator,
            len(self.domain.queries_host),
            inputs=[
                self.samples,
                self.likelihoods,
                self.neural_guide is not None and self.kappa == 0.0,
                self.kinds,
                self.neighbors,
                self.weights,
                self.solar,
                self.motor,
                self.field,
                self.boundary_proxy,
                self.environment,
                self.solar_scale,
                self.emission_coefficient / self.h,
                self.radiation_mode == "nonlinear",
                wp.vec4(*drive_power),
                self.friction_sectors,
                self.friction_over_h,
                self.next_field,
                self.sampling_error,
            ],
            device=self.device,
        )

    def _apply(self, drive_power=None):
        power = self.drive_power if drive_power is None else drive_power
        if self.radiation_mode == "nonlinear":
            # The previous time field must remain frozen during ALL Picard
            # iterations. Publish only a converged candidate, once per step.
            proxy = self.field.numpy()
            self.boundary_proxy.assign(proxy)
            for iteration in range(1, self.nonlinear_max_iterations + 1):
                self._evaluate_operator(power)
                candidate = self.next_field.numpy()
                if not np.isfinite(candidate).all() or np.any(candidate <= 0):
                    raise RuntimeError("Nonphysical nonlinear radiation iterate; temperature field was not published")
                if candidate.max() > self.radiation_bound:
                    raise RuntimeError(
                        "Nonlinear radiation exceeded --mesh-radiation-temperature-bound; increase it and restart"
                    )
                defect = float(np.max(np.abs(candidate - proxy)))
                self.nonlinear_iterations = iteration
                self.nonlinear_defect = defect
                if defect <= self.nonlinear_tolerance:
                    break
                wp.launch(
                    relax_boundary_proxy,
                    len(proxy),
                    inputs=[self.boundary_proxy, self.next_field, self.nonlinear_relaxation],
                    device=self.device,
                )
                proxy = (1.0 - self.nonlinear_relaxation) * proxy + self.nonlinear_relaxation * candidate
            else:
                raise RuntimeError(
                    f"Nonlinear radiation did not converge in {self.nonlinear_max_iterations} iterations "
                    f"(fixed-point defect {self.nonlinear_defect:g} K); field was not published"
                )
        else:
            self._evaluate_operator(power)
        self.field, self.next_field = self.next_field, self.field
        self.field_version += 1
        self.temperatures = self.field.numpy()
        self.transient_temperatures = self.temperatures.copy()
        self.error = self.sampling_error.numpy()
        if not np.isfinite(self.temperatures).all() or np.any(self.temperatures <= 0):
            raise RuntimeError("Nonphysical mesh temperatures")

    def set_drive_power(self, power):
        """Deposit computed drive losses [W] inside actual axle-spindle meshes."""
        power = np.asarray(power, dtype=float)
        if power.shape != (4,) or not np.isfinite(power).all() or np.any(power < 0):
            raise ValueError("Drive heat must be four nonnegative finite powers")
        supplied = power if self.sources else np.zeros(4)
        changed = not np.array_equal(supplied, self.drive_power)
        self.drive_power = supplied.copy()
        if changed and self.ready and self.mode == "steady":
            self._apply()

    def set_friction_power(self, power):
        """Set nonnegative material-sector surface powers [W], shape [4, 32]."""
        power = np.asarray(power, dtype=float)
        if power.shape != self.friction_power.shape or not np.isfinite(power).all() or np.any(power < 0):
            raise ValueError("Expected four wheels of finite nonnegative friction sector powers")
        # Validate support before queuing energy, so no input can disappear.
        self.friction_surface.flux(power)
        changed = not np.array_equal(power, self.friction_power)
        self.friction_power = power.copy()
        if changed and self.ready and self.mode == "steady":
            self.friction_over_h.assign(self.friction_surface.flux(power) / self.h)
            self._apply()

    def advance_transient(self, dt):
        """Advance backward-Euler diffusion in fixed thermal time increments."""
        if not np.isfinite(dt) or dt < 0:
            raise ValueError("Thermal elapsed time must be finite and nonnegative")
        if self.mode != "transient":
            return
        if dt > 0:
            self.thermal_events.append((dt, self.drive_power.copy(), self.friction_power.copy()))
            self.pending_time += dt
        if not self.ready:
            return
        while self.pending_time + 1e-10 >= self.time_step:
            needed = self.time_step
            energy = np.zeros(4)
            friction_energy = np.zeros_like(self.friction_power)
            while needed > 1e-10 and self.thermal_events:
                duration, power, friction = self.thermal_events.popleft()
                used = min(duration, needed)
                energy += power * used
                friction_energy += friction * used
                needed -= used
                if duration - used > 1e-10:
                    self.thermal_events.appendleft((duration - used, power, friction))
            self.friction_over_h.assign(self.friction_surface.flux(friction_energy / self.time_step) / self.h)
            self._apply(energy / self.time_step)
            self.friction_energy += friction_energy
            self.pending_time = max(0.0, self.pending_time - self.time_step)
            self.transient_time += self.time_step

    def evaluate_points(self, points, transient=False):
        """Interpolate the actual mesh's vertex field at display locations [m]."""
        points = np.asarray(points, dtype=np.float32)
        result = wp.full(len(points), self.initial, dtype=float, device=self.device)
        if self.ready:
            wp.launch(
                sample_surface_field,
                len(points),
                inputs=[
                    self.domain.mesh.id,
                    self.domain.diameter,
                    self.domain.mesh.indices,
                    self.field,
                    wp.array(points, dtype=wp.vec3, device=self.device),
                    result,
                ],
                device=self.device,
            )
        return result.numpy()

    def save(self, output):
        """Save temperatures, geometry, numerical assumptions and sampling errors."""
        output = Path(output)
        report = {
            "geometry": "actual_triangle_mesh",
            "ready": self.ready,
            "progress": self.progress,
            "mode": self.mode,
            "thermal_time_s": self.transient_time,
            "pending_time_s": self.pending_time,
            "time_step_s": self.time_step,
            "conductivity_W_m_K": self.conductivity,
            "density_kg_m3": self.density,
            "specific_heat_J_kg_K": self.specific_heat,
            "volume_m3": self.domain.volume,
            "surface_area_m2": float(self.domain.areas.sum()),
            "query_count": len(self.domain.queries_host),
            "samples": self.samples,
            "guiding": self.guiding,
            "neural_guiding_device": self.device.alias
            if self.gpu_neural
            else "cpu"
            if self.guiding == "neural"
            else None,
            "guiding_representation": {
                "off": "uniform",
                "pilot": "single vMF plus uniform, first direction",
                "neural": "spatial neural vMF mixture plus uniform, every direction",
            }[self.guiding],
            "guiding_active_query_fraction": self.guiding_active_fraction,
            "guiding_pilot_paths_per_query": self.samples if self.guiding != "off" else 0,
            "epsilon_m": self.domain.epsilon,
            "cache_spacing_m": self.domain.spacing,
            "interpolation_fallbacks": int(self.fallbacks.numpy()[0]),
            "epsilon_origin_regularizations": int(self.regularizations.numpy()[0]),
            "radiation_h_W_m2_K": self.h,
            "radiation_model": "Stefan-Boltzmann T^4"
            if self.radiation_mode == "nonlinear"
            else "fixed secant linearization",
            "radiation_reference_h_role": "sampling preconditioner"
            if self.radiation_mode == "nonlinear"
            else "heat law",
            "emission_coefficient_W_m2_K4": self.emission_coefficient,
            "nonlinear_temperature_bound_K": self.radiation_bound,
            "nonlinear_iterations_last_step": self.nonlinear_iterations,
            "nonlinear_fixed_point_defect_K": self.nonlinear_defect,
            "nonlinear_tolerance_K": self.nonlinear_tolerance,
            "drive_deposition": "actual axle-spindle volumes; one-way drive losses",
            "friction_deposition": "32 rotating material sectors per wheel; actual outer tread triangles; uniform across width",
            "friction_energy_into_wheels_J": self.friction_energy.sum(axis=1).tolist(),
            "friction_power_into_wheels_W": self.friction_power.sum(axis=1).tolist(),
            "max_sampling_standard_error_K": float(self.error.max()),
            "calculation_boundary": self.metadata,
            "limitations": "Uniform uncalibrated material; ideal bonded interfaces; frozen geometry/illumination; gray-body environment radiation without mutual exchange; finite sample/cache/epsilon/time-step/fixed-point errors",
        }
        np.savez_compressed(
            output / "mesh_temperature.npz",
            points=self.domain.points,
            triangles=self.domain.triangles,
            queries=self.domain.queries_host,
            temperature_K=self.temperatures,
            standard_error_K=self.error,
            friction_face_sector=self.friction_surface.face_sector,
            friction_sector_area_m2=self.friction_surface.areas,
            friction_sector_flux_W_m2=self.friction_over_h.numpy() * self.h,
            radiation_flux_W_m2=self.emission_coefficient
            * (self.temperatures[: len(self.domain.points)] - self.environment)
            * (self.temperatures[: len(self.domain.points)] + self.environment)
            * (self.temperatures[: len(self.domain.points)] ** 2 + self.environment**2)
            if self.radiation_mode == "nonlinear"
            else self.h * (self.temperatures[: len(self.domain.points)] - self.environment),
            ready=self.ready,
            metadata=json.dumps(report),
        )
        return report
