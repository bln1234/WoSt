# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Directional solar Robin WoSt on a chassis box and four solid cylinders.

This diagnostic uses the regularized convex-domain Green weights of
thermal_wost. The volume grid caches point queries. An optional boundary
response cache supports changing the sun direction without retracing walks.
No mutual shadows are modeled.
"""

import numpy as np
import warp as wp

from .thermal_wost import cylinder_interior

RIM_NORMAL_BINS = wp.constant(16)


@wp.kernel
def initialize_solar_random_states(states: wp.array[wp.uint32]):
    i = wp.tid()
    states[i] = wp.rand_init(941, i)


@wp.kernel
def advance_solar_paths(
    extents: wp.array[wp.vec3],
    parameters: wp.array[wp.vec3],
    sun: wp.vec3,
    queries_per_body: int,
    samples: int,
    epsilon_ratio: float,
    steps: int,
    positions: wp.array[wp.vec3],
    weights: wp.array[float],
    scores: wp.array[wp.vec2],
    directional_scores: wp.array2d[float],
    random_states: wp.array[wp.uint32],
):
    i = wp.tid()
    body = i // (queries_per_body * samples)
    size = extents[body]
    # Radiation h/k, contact h/k, signed hub radius (inner side).
    p = parameters[body]
    epsilon = epsilon_ratio * wp.min(size[0], wp.min(size[1], size[2]))
    x = positions[i]
    weight = weights[i]
    score = wp.vec2(0.0)
    if directional_scores.shape[0] == 0:
        score = scores[i]
    rng = random_states[i]
    for _ in range(steps):
        if weight <= 1.0e-4:
            break
        distance = wp.min(size[0] - wp.abs(x[0]), wp.min(size[1] - wp.abs(x[1]), size[2] - wp.abs(x[2])))
        if body < 4:
            distance = wp.min(size[0] - wp.sqrt(x[0] * x[0] + x[2] * x[2]), size[1] - wp.abs(x[1]))
        distance = wp.max(distance, epsilon * 0.5)
        radius = wp.min(2.0 * wp.length(size), wp.max(distance, wp.sqrt(6.70 * distance / wp.max(p[0], p[1]))))
        direction = wp.sample_unit_sphere_surface(rng)
        travel = radius
        normal = wp.vec3(0.0)
        hit_boundary = bool(False)
        if body < 4:
            a = direction[0] * direction[0] + direction[2] * direction[2]
            b = x[0] * direction[0] + x[2] * direction[2]
            c = x[0] * x[0] + x[2] * x[2] - size[0] * size[0]
            if a > 1.0e-12:
                t = (-b + wp.sqrt(wp.max(0.0, b * b - a * c))) / a
                if t > 0.0 and t < travel:
                    travel = t
                    hit = x + t * direction
                    normal = wp.vec3(hit[0] / size[0], 0.0, hit[2] / size[0])
                    hit_boundary = True
        for axis in range(3):
            if body == 4 or axis == 1:
                if wp.abs(direction[axis]) > 1.0e-12:
                    sign = wp.where(direction[axis] > 0.0, 1.0, -1.0)
                    t = (sign * size[axis] - x[axis]) / direction[axis]
                    if t > 0.0 and t < travel:
                        travel = t
                        normal = wp.vec3(0.0)
                        normal[axis] = sign
                        hit_boundary = True
        x = x + travel * direction
        if hit_boundary:
            contact = body < 4 and normal[1] * p[2] < 0.0 and x[0] * x[0] + x[2] * x[2] <= p[2] * p[2]
            mu = wp.where(contact, p[1], p[0])
            factor = travel * (1.0 - travel / radius) / wp.max(wp.dot(normal, direction), 1.0e-12)
            absorption = wp.clamp(mu * factor, 0.0, 1.0)
            contribution = weight * absorption
            if directional_scores.shape[0] == 0:
                if contact:
                    score += wp.vec2(contribution, 0.0)
                else:
                    score += wp.vec2(0.0, contribution * wp.max(0.0, wp.dot(normal, sun)))
            elif contact:
                directional_scores[i, 0] += contribution
            elif body == 4 or normal[1] != 0.0:
                # Channels 1-6 are the signed axis normals of the box and wheel caps.
                for axis in range(3):
                    if normal[axis] != 0.0:
                        face = 1 + 2 * axis + wp.where(normal[axis] < 0.0, 1, 0)
                        directional_scores[i, face] += contribution
            else:
                # Interpolate between adjacent rim normals in the local XZ plane.
                angle = wp.atan2(normal[2], normal[0])
                coordinate = (angle + 2.0 * wp.pi) * (float(RIM_NORMAL_BINS) / (2.0 * wp.pi))
                lower = int(wp.floor(coordinate))
                fraction = coordinate - float(lower)
                directional_scores[i, 7 + lower % RIM_NORMAL_BINS] += contribution * (1.0 - fraction)
                directional_scores[i, 7 + (lower + 1) % RIM_NORMAL_BINS] += contribution * fraction
            weight *= 1.0 - absorption
        if body < 4:
            x = cylinder_interior(x, size[0], size[1], epsilon)
        else:
            for axis in range(3):
                x[axis] = wp.clamp(x[axis], -size[axis] + epsilon, size[axis] - epsilon)
    positions[i] = x
    weights[i] = weight
    if directional_scores.shape[0] == 0:
        scores[i] = score
    random_states[i] = rng


class SolarSteadyWoSt:
    """Cache 3-D hub and directional-irradiation responses on five convex domains."""

    def __init__(self, geometry, chassis_bounds, settings, device=None, resolution=9, *, directional=False):
        self.directional = directional
        self.device = wp.get_device(device)
        self.samples = settings["wost_samples"]
        self.resolution = resolution
        self.epsilon = settings["wost_epsilon"]
        self.flux = settings["solar_flux"]
        elevation = np.deg2rad(settings["sun_elevation"])
        self.sun = np.array([np.cos(elevation), 0.0, np.sin(elevation)])
        if self.samples < 2 or resolution < 3 or not 0 < self.epsilon < 0.1:
            raise ValueError("Invalid solar WoSt sampling settings")
        if not 0 < settings["sun_elevation"] < 90 or self.flux < 0:
            raise ValueError("Sun elevation must be in (0, 90) degrees and flux nonnegative")
        low, high = np.asarray(chassis_bounds)
        self.centers = np.array([g[0] for g in geometry] + [(low + high) / 2])
        self.extents = np.array([[r, b / 2, r] for _, r, b in geometry] + [(high - low) / 2])
        if np.any(self.extents <= 0):
            raise ValueError("Solar domains must have positive dimensions")
        self.environment = (0.5 * (settings["sky_temperature"] ** 4 + settings["ground_temperature"] ** 4)) ** 0.25
        # Linearize about the hottest isolated illuminated-face equilibrium.
        # h = eps*sigma*(Tref+Tenv)*(Tref^2+Tenv^2) is a secant coefficient.
        emissivity, alpha = settings["wheel_emissivity"], settings["wheel_absorptivity"]
        sigma = 5.670374419e-8
        if emissivity <= 0 or self.environment <= 0:
            raise ValueError("Solar radiation requires positive emissivity and environment temperature")
        reference = (self.environment**4 + alpha * self.flux / (emissivity * sigma)) ** 0.25
        self.h = emissivity * sigma * (reference + self.environment) * (reference**2 + self.environment**2)
        self.solar_scale = alpha * self.flux / self.h
        parameters = np.zeros((5, 3))
        parameters[:, 0] = self.h / settings["wheel_conductivity"]
        for slot, (center, r, _) in enumerate(geometry):
            hub = settings["wheel_hub_ratio"] * r
            parameters[slot, 1] = settings["wheel_drive_conductance"] / (
                np.pi * hub**2 * settings["wheel_conductivity"]
            )
            parameters[slot, 2] = np.copysign(hub, center[1])
        points = []
        unit = np.stack(np.meshgrid(*([np.linspace(-1, 1, resolution)] * 3), indexing="ij"), axis=-1).reshape(-1, 3)
        for slot, size in enumerate(self.extents):
            local = unit * size
            eps = self.epsilon * size.min()
            local = np.clip(local, -size + eps, size - eps)
            if slot < 4:
                radial = np.linalg.norm(local[:, [0, 2]], axis=1)
                local[:, [0, 2]] *= np.minimum(1, (size[0] - eps) / np.maximum(radial, 1e-12))[:, None]
            points.append(local)
        self.queries = np.array(points, dtype=np.float32)
        positions = np.repeat(self.queries.reshape(-1, 3), self.samples, axis=0)
        count = len(positions)
        self.positions = wp.array(positions, dtype=wp.vec3, device=self.device)
        self.weights = wp.ones(count, dtype=float, device=self.device)
        self.scores = wp.zeros(0 if directional else count, dtype=wp.vec2, device=self.device)
        self.directional_scores = wp.empty((0, 0), dtype=float, device=self.device)
        if directional:
            angles = np.arange(RIM_NORMAL_BINS) * (2 * np.pi / RIM_NORMAL_BINS)
            axes = np.stack((np.eye(3), -np.eye(3)), axis=1).reshape(-1, 3)
            rim = np.column_stack((np.cos(angles), np.zeros_like(angles), np.sin(angles)))
            self.boundary_normals = np.vstack((axes, rim))
            self.directional_scores = wp.zeros((count, 1 + len(self.boundary_normals)), dtype=float, device=self.device)
            self.body_sun = np.broadcast_to(self.sun, (5, 3)).copy()
        self.rng = wp.empty(count, dtype=wp.uint32, device=self.device)
        wp.launch(initialize_solar_random_states, count, inputs=[self.rng], device=self.device)
        self.sizes = wp.array(self.extents, dtype=wp.vec3, device=self.device)
        self.parameters = wp.array(parameters, dtype=wp.vec3, device=self.device)
        self.ready, self.progress, self.launches = False, 0.0, 0
        self.temperatures = None
        center, half_range = settings.get("initial_temperature", 293.15), settings.get("temperature_color_rise", 20.0)
        self.color_limits = (center - half_range, center + half_range)
        self.transient_temperatures = np.full((5, resolution, resolution, resolution), center)
        self.transient_time = 0.0
        # One relaxation mode per domain, using the same estimated heat
        # capacities as ThermalNewton. This retains the WoSt spatial shape;
        # it does not solve the spatial transient heat equation.
        r, half = self.extents[:4, 0], self.extents[:4, 1]
        hub = settings["wheel_hub_ratio"] * r
        area = 4 * np.pi * r * half + 2 * np.pi * r**2 - np.pi * hub**2
        box = self.extents[4]
        box_area = 8 * (box[0] * box[1] + box[0] * box[2] + box[1] * box[2])
        self.capacity = np.r_[
            np.full(4, settings.get("wheel_mass", 5.0) * settings.get("wheel_specific_heat", 500.0)),
            settings.get("chassis_heat_capacity", 35000.0),
        ]
        self.loss_conductance = np.r_[self.h * area + settings["wheel_drive_conductance"], self.h * box_area]
        self.time_constants = self.capacity / self.loss_conductance

    def advance(self, steps=128):
        """Advance bounded work, publishing only after all paths complete."""
        if self.ready:
            return
        wp.launch(
            advance_solar_paths,
            self.positions.size,
            inputs=[
                self.sizes,
                self.parameters,
                wp.vec3(*self.sun),
                self.resolution**3,
                self.samples,
                self.epsilon,
                steps,
                self.positions,
                self.weights,
                self.scores,
                self.directional_scores,
                self.rng,
            ],
            device=self.device,
        )
        self.launches += 1
        if self.launches % 4:
            return
        self.progress = float(np.mean(self.weights.numpy() <= 1e-4))
        if self.progress == 1.0:
            values = self.directional_scores.numpy() if self.directional else self.scores.numpy()
            channels = len(self.boundary_normals) + 1 if self.directional else 2
            values = values.reshape((5,) + (self.resolution,) * 3 + (self.samples, channels))
            self.mean_response = values.mean(axis=-2)
            values -= self.mean_response[..., None, :]
            self.covariance = (values.swapaxes(-1, -2) @ values) / (self.samples * (self.samples - 1))
            if not self.directional:
                self.response = self.mean_response
            self.ready = True

    def update_temperatures(self, gearbox, sun_directions=None):
        """Reconstruct steady temperatures and sampling errors [K].

        Args:
            gearbox: Four gearbox temperatures [K].
            sun_directions: Unit directions to the sun in each of the four wheel frames
                and the chassis frame. Requires the directional cache.
        """
        if not self.ready:
            return
        self.gearbox = np.asarray(gearbox).copy()
        differences = np.r_[self.gearbox - self.environment, 0.0]
        if self.directional:
            if sun_directions is not None:
                self.body_sun = np.asarray(sun_directions).copy()
            incidence = np.maximum(self.body_sun @ self.boundary_normals.T, 0.0)
            solar_response = np.einsum("bxyzi,bi->bxyz", self.mean_response[..., 1:], incidence)
            self.response = np.stack((self.mean_response[..., 0], solar_response), axis=-1)
            coefficients = np.column_stack((differences, self.solar_scale * incidence))
        else:
            coefficients = np.column_stack((differences, np.full(5, self.solar_scale)))
        self.temperatures = self.environment + np.einsum("bxyzi,bi->bxyz", self.mean_response, coefficients)
        self.error = np.sqrt(
            np.maximum(0, np.einsum("bxyzij,bi,bj->bxyz", self.covariance, coefficients, coefficients))
        )

    def advance_transient(self, dt):
        """Advance a heat-capacity relaxation approximation by thermal time [s].

        Each domain obeys dT/dt = (T_WoSt - T)/tau at its cached queries,
        with tau = heat capacity / total boundary conductance. A common
        spatial shape and one time constant per domain approximate diffusion.
        This field is independent of the original mean-temperature network.
        """
        if not np.isfinite(dt) or dt < 0:
            raise ValueError("Thermal time step must be finite and nonnegative")
        if not self.ready or self.temperatures is None or dt == 0:
            return
        fraction = -np.expm1(-dt / self.time_constants)
        self.transient_temperatures += fraction[:, None, None, None] * (self.temperatures - self.transient_temperatures)
        self.transient_time += dt

    def evaluate(self, body, local_points, transient=False):
        """Trilinearly interpolate cached temperature queries at local points [m]."""
        n = self.resolution
        coordinates = np.clip((local_points / self.extents[body] + 1) * (n - 1) / 2, 0, n - 1)
        lower = np.minimum(coordinates.astype(int), n - 2)
        fraction = coordinates - lower
        result = np.zeros(len(local_points))
        field = self.transient_temperatures if transient else self.temperatures
        for corner in np.ndindex(2, 2, 2):
            index = lower + corner
            weight = np.prod(np.where(np.array(corner), fraction, 1 - fraction), axis=1)
            result += weight * field[body, index[:, 0], index[:, 1], index[:, 2]]
        return result

    def save(self, output):
        """Export the actual query fields and their approximation assumptions."""
        ready = self.ready and self.temperatures is not None
        body_sun = self.body_sun if self.directional else np.broadcast_to(self.sun, (5, 3))
        np.savez_compressed(
            output / "solar_steady_wost.npz",
            ready=ready,
            completed_fraction=self.progress,
            temperature_K=self.temperatures if ready else np.empty(0),
            standard_error_K=self.error if ready else np.empty(0),
            query_points_local_m=self.queries,
            centers_m=self.centers,
            half_extents_m=self.extents,
            sun_direction=self.sun,
            body_sun_directions=body_sun,
            solar_flux_W_m2=self.flux,
            color_limits_K=self.color_limits,
            hub_solar_response=self.response if ready else np.empty(0),
            gearbox_temperature_K=self.gearbox if ready else np.empty(0),
            radiation_h_W_m2K=self.h,
            transient_temperature_K=self.transient_temperatures,
            transient_time_s=self.transient_time,
            relaxation_time_constants_s=self.time_constants,
        )
        return {
            "ready": ready,
            "completed_fraction": self.progress,
            "solar_flux_W_m2": self.flux,
            "sun_direction": self.sun.tolist(),
            "method": "regularized Robin WoSt; four cylinders and chassis box",
            "assumptions": (
                ("pose-dependent solar incidence" if self.directional else "frozen rover attitude")
                + "; no mutual shadows; secant-linearized radiation; steady one-way prediction"
            ),
            "temperature_range_K": [float(self.temperatures.min()), float(self.temperatures.max())] if ready else None,
            "transient_method": "one heat-capacity relaxation mode per domain toward WoSt; not spatial transient diffusion",
            "transient_time_s": self.transient_time,
            "relaxation_time_constants_s": self.time_constants.tolist(),
        }
