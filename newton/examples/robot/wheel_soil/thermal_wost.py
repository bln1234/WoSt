# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Regularized Robin walk on stars on equivalent solid cylindrical wheels.

Solve Laplace's equation, with finite-conductance hub contact and linearized
external radiation. This is a one-way steady prediction, not a transient state.
The convex cylinder permits analytic first-hit and conservative star-radius
queries. Boundary hits are displaced inward by epsilon: this introduces a
geometric bias, separate from Monte Carlo error and the bounded residual tail.
No finite-element or volume-grid solve is used; the r/y grid stores queries only.
"""

import numpy as np
import warp as wp

from .temperature_palette import wheel_heat_colors


@wp.func
def cylinder_interior(p: wp.vec3, radius: float, half_width: float, epsilon: float):
    radial = wp.sqrt(p[0] * p[0] + p[2] * p[2])
    scale = wp.min(1.0, (radius - epsilon) / wp.max(radial, 1.0e-12))
    return wp.vec3(p[0] * scale, wp.clamp(p[1], -half_width + epsilon, half_width - epsilon), p[2] * scale)


@wp.kernel
def initialize_paths(
    queries: wp.array[wp.vec3],
    samples: int,
    seed: int,
    positions: wp.array[wp.vec3],
    weights: wp.array[float],
    scores: wp.array[float],
    random_states: wp.array[wp.uint32],
):
    i = wp.tid()
    positions[i] = queries[i // samples]
    weights[i] = 1.0
    scores[i] = 0.0
    random_states[i] = wp.rand_init(seed, i)


@wp.kernel
def advance_paths(
    geometry: wp.array[wp.vec3],
    coefficients: wp.array2d[float],
    queries_per_wheel: int,
    samples: int,
    epsilon_ratio: float,
    tail_tolerance: float,
    steps_per_launch: int,
    positions: wp.array[wp.vec3],
    weights: wp.array[float],
    scores: wp.array[float],
    random_states: wp.array[wp.uint32],
):
    i = wp.tid()
    wheel = i // (samples * queries_per_wheel)
    radius = geometry[wheel][0]
    half_width = geometry[wheel][1]
    hub_radius = geometry[wheel][2]
    epsilon = epsilon_ratio * wp.min(radius, half_width)
    mu_max = wp.max(
        wp.max(coefficients[wheel, 0], coefficients[wheel, 1]), wp.max(coefficients[wheel, 2], coefficients[wheel, 3])
    )
    x = positions[i]
    weight = weights[i]
    score = scores[i]
    rng = random_states[i]
    for _ in range(steps_per_launch):
        if weight <= tail_tolerance:
            break
        distance = wp.min(radius - wp.sqrt(x[0] * x[0] + x[2] * x[2]), half_width - wp.abs(x[1]))
        distance = wp.max(distance, epsilon * 0.5)
        # For a convex cylinder, n.(z-x) >= d. Hence G/P <= 4 R^2/(27 d).
        # This sufficient bound makes every Robin factor 1-mu*G/P nonnegative.
        star_radius = wp.min(
            2.0 * wp.sqrt(radius * radius + half_width * half_width),
            wp.max(distance, wp.sqrt(6.70 * distance / mu_max)),
        )
        direction = wp.sample_unit_sphere_surface(rng)
        travel = star_radius
        boundary = int(-1)
        normal = wp.vec3(0.0)
        a = direction[0] * direction[0] + direction[2] * direction[2]
        b = x[0] * direction[0] + x[2] * direction[2]
        c = x[0] * x[0] + x[2] * x[2] - radius * radius
        if a > 1.0e-12:
            t = (-b + wp.sqrt(wp.max(0.0, b * b - a * c))) / a
            if t > 0.0 and t < travel:
                travel = t
                boundary = 0
                hit = x + t * direction
                normal = wp.vec3(hit[0] / radius, 0.0, hit[2] / radius)
        if wp.abs(direction[1]) > 1.0e-12:
            sign = wp.where(direction[1] > 0.0, 1.0, -1.0)
            t = (sign * half_width - x[1]) / direction[1]
            if t > 0.0 and t < travel:
                travel = t
                hit = x + t * direction
                normal = wp.vec3(0.0, sign, 0.0)
                boundary = 3
                if sign < 0.0:
                    boundary = 2
                    if hit[0] * hit[0] + hit[2] * hit[2] <= hub_radius * hub_radius:
                        boundary = 1
        x = x + travel * direction
        if boundary >= 0:
            # Positive Green convention: G/P = r(1-r/R)/(n.direction).
            factor = travel * (1.0 - travel / star_radius) / wp.max(wp.dot(normal, direction), 1.0e-12)
            absorption = wp.clamp(coefficients[wheel, boundary] * factor, 0.0, 1.0)
            # Unit hub temperature; other Robin targets are zero. Linearity
            # subsequently reconstructs each wheel's physical temperatures.
            if boundary == 1:
                score += weight * absorption
            weight *= 1.0 - absorption
        # A controlled inward offset avoids singular boundary-origin queries.
        x = cylinder_interior(x, radius, half_width, epsilon)
    positions[i] = x
    weights[i] = weight
    scores[i] = score
    random_states[i] = rng


class WheelSteadyWoSt:
    """Estimate the hub-temperature influence field for each wheel on CPU/CUDA.

    Exterior flux is linearized about the solar/radiation equilibrium, so the
    zero-contact solution is exact. Contact replaces radiation on the hub disk.
    Conductivity is an effective solid-wheel estimate, not a calibrated material.
    """

    def __init__(
        self,
        geometry,
        settings,
        device=None,
        samples=128,
        resolution=17,
        conductivity=5.0,
        hub_ratio=0.25,
        epsilon_ratio=0.005,
        seed=41,
    ):
        self.device = wp.get_device(device)
        self.samples, self.resolution = samples, resolution
        self.conductivity, self.hub_ratio = conductivity, hub_ratio
        self.epsilon_ratio, self.tail_tolerance = epsilon_ratio, 1.0e-4
        if samples < 2 or resolution < 3 or conductivity <= 0 or not 0 < hub_ratio <= 1:
            raise ValueError("Invalid WoSt samples, query resolution, conductivity or hub radius")
        if not 0 < epsilon_ratio < 0.1:
            raise ValueError("WoSt epsilon ratio must be in (0, 0.1)")
        self.geometry = np.array([[r, b / 2, hub_ratio * r] for _, r, b in geometry], dtype=np.float32)
        if not np.isfinite(self.geometry).all() or np.any(self.geometry <= 0):
            raise ValueError("Wheel dimensions must be positive and finite")
        sigma = 5.670374419e-8
        emissivity = settings["wheel_emissivity"]
        conductance = settings["wheel_drive_conductance"]
        if emissivity <= 0:
            raise ValueError("Steady wheel radiation requires positive emissivity")
        self.contact_h = conductance / (np.pi * self.geometry[:, 2].astype(float) ** 2)
        r, half = self.geometry[:, 0].astype(float), self.geometry[:, 1].astype(float)
        self.exposed_area = 4 * np.pi * r * half + 2 * np.pi * r**2 - np.pi * self.geometry[:, 2] ** 2
        solar_power = settings["wheel_absorptivity"] * settings["solar_flux"] * (4 * r * half)
        environment4 = 0.5 * (settings["ground_temperature"] ** 4 + settings["sky_temperature"] ** 4)
        self.exterior_temperature = (environment4 + solar_power / (self.exposed_area * emissivity * sigma)) ** 0.25
        self.radiation_h = 4 * emissivity * sigma * self.exterior_temperature**3
        if np.any(self.radiation_h <= 0):
            raise ValueError("Steady Robin radiation needs positive equilibrium temperature")
        mu = np.repeat((self.radiation_h / conductivity)[:, None], 4, axis=1)
        mu[:, 1] = self.contact_h / conductivity
        self.coefficients_host = mu
        points = []
        for radius, half_width, _ in self.geometry:
            epsilon = epsilon_ratio * min(radius, half_width)
            for y in np.linspace(-half_width, half_width, resolution):
                for radial in np.linspace(0, radius, resolution):
                    points.append(
                        [min(radial, radius - epsilon), np.clip(y, -half_width + epsilon, half_width - epsilon), 0]
                    )
        self.queries_host = np.array(points, dtype=np.float32)
        self.queries = wp.array(self.queries_host, dtype=wp.vec3, device=self.device)
        self.geometry_device = wp.array(self.geometry, dtype=wp.vec3, device=self.device)
        self.coefficients = wp.array(mu, dtype=float, device=self.device)
        count = len(points) * samples
        self.positions = wp.empty(count, dtype=wp.vec3, device=self.device)
        self.weights = wp.empty(count, dtype=float, device=self.device)
        self.scores = wp.empty(count, dtype=float, device=self.device)
        self.random_states = wp.empty(count, dtype=wp.uint32, device=self.device)
        wp.launch(
            initialize_paths,
            count,
            inputs=[self.queries, samples, seed, self.positions, self.weights, self.scores, self.random_states],
            device=self.device,
        )
        self.ready, self.progress, self.launches = False, 0.0, 0
        self.response = self.standard_error = None
        self.temperatures = self.temperature_error = None
        self.gear_temperature = None
        self.color_initial = settings.get("initial_temperature", 293.15)
        self.color_rise = settings.get("temperature_color_rise", 0.2)
        self.color_limits = (self.color_initial - self.color_rise, self.color_initial + self.color_rise)

    def advance(self, steps=128):
        """Advance bounded work without discarding or zero-filling long paths."""
        if self.ready:
            return
        wp.launch(
            advance_paths,
            self.positions.size,
            inputs=[
                self.geometry_device,
                self.coefficients,
                self.resolution**2,
                self.samples,
                self.epsilon_ratio,
                self.tail_tolerance,
                steps,
                self.positions,
                self.weights,
                self.scores,
                self.random_states,
            ],
            device=self.device,
        )
        self.launches += 1
        if self.launches % 4:
            return
        weights = self.weights.numpy()
        self.progress = float(np.mean(weights <= self.tail_tolerance))
        if self.progress == 1.0:
            values = self.scores.numpy().reshape(len(self.geometry), self.resolution, self.resolution, self.samples)
            self.response = values.mean(axis=-1)
            self.standard_error = values.std(axis=-1, ddof=1) / np.sqrt(self.samples)
            self.ready = True

    def update_temperatures(self, gear_temperature):
        """Reconstruct a frozen-boundary steady prediction from the cached basis."""
        if not self.ready:
            return
        self.gear_temperature = np.asarray(gear_temperature, dtype=float).copy()
        difference = self.gear_temperature - self.exterior_temperature
        self.temperatures = self.exterior_temperature[:, None, None] + self.response * difference[:, None, None]
        self.temperature_error = self.standard_error * np.abs(difference[:, None, None])
        self.color_limits = (self.color_initial - self.color_rise, self.color_initial + self.color_rise)

    def texture(self, wheel, initial_temperature=293.15, temperature_rise=0.2):
        """Return a blue-white-yellow-red texture relative to initial temperature."""
        self.color_initial, self.color_rise = initial_temperature, temperature_rise
        self.color_limits = (initial_temperature - temperature_rise, initial_temperature + temperature_rise)
        rgb = wheel_heat_colors(self.temperatures[wheel], initial_temperature, temperature_rise)
        # Texture loaders flip image rows; UV v=0 denotes the inner hub face.
        return np.ascontiguousarray(np.flipud(np.rint(rgb * 255).astype(np.uint8)))

    def save(self, output):
        """Save raw query estimates and assumptions, including unfinished status."""
        metadata = {
            "method": "regularized Robin WoSt on equivalent convex cylinders",
            "ready": self.ready,
            "completed_fraction": self.progress,
            "samples_per_query": self.samples,
            "resolution": self.resolution,
            "conductivity_W_mK": self.conductivity,
            "hub_radius_ratio": self.hub_ratio,
            "epsilon_ratio": self.epsilon_ratio,
            "residual_response_bound": self.tail_tolerance,
            "coupling": "one-way frozen gearbox temperature; no transient feedback",
            "radiation": "linearized at uniform solar-radiation equilibrium; no shadows",
            "geometry": "solid equivalent cylinders; axisymmetric query interpolation",
        }
        if self.ready and self.temperatures is not None:
            np.savez_compressed(
                output / "wheel_steady_wost.npz",
                ready=True,
                temperature_K=self.temperatures,
                standard_error_K=self.temperature_error,
                hub_response=self.response,
                query_points_local_m=self.queries_host,
                geometry=self.geometry,
                gearbox_temperature_K=self.gear_temperature,
                exterior_equilibrium_K=self.exterior_temperature,
                contact_h_W_m2K=self.contact_h,
                radiation_h_W_m2K=self.radiation_h,
                color_limits_K=self.color_limits,
            )
            metadata["temperature_min_K"] = self.temperatures.min(axis=(1, 2)).tolist()
            metadata["temperature_max_K"] = self.temperatures.max(axis=(1, 2)).tolist()
            metadata["max_sampling_standard_error_K"] = float(self.temperature_error.max())
        else:
            # Replace an older run's field rather than leaving stale temperatures.
            np.savez_compressed(
                output / "wheel_steady_wost.npz",
                ready=False,
                completed_fraction=self.progress,
                temperature_K=np.empty((0,)),
            )
        return metadata
