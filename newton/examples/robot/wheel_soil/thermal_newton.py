# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Local Warp integration of the rover's 25-node vacuum thermal network.

Uses the same engineering estimates as lunar_rover_parameters.m. Float64
explicit midpoint integration uses small, conservatively stability-limited
steps; electrical heat is held at its interval average, as in the MATLAB backend.
"""

import csv
import math
from pathlib import Path

import numpy as np
import warp as wp


@wp.func
def thermal_rates(
    temperature: wp.array[wp.float64],
    power: wp.array[wp.float64],
    capacity: wp.array[wp.float64],
    radiation: wp.array[wp.float64],
    edges: wp.array2d[wp.float64],
    environment4: wp.float64,
    rate: wp.array[wp.float64],
):
    rejected = wp.float64(0.0)
    for i in range(25):
        t = temperature[i]
        q = radiation[i] * (t * t * t * t - environment4)
        rejected += q
        rate[i] = power[i] - q
    for edge in range(edges.shape[0]):
        i = int(edges[edge, 0])
        j = int(edges[edge, 1])
        q = edges[edge, 2] * (temperature[i] - temperature[j])
        rate[i] -= q
        rate[j] += q
    for i in range(25):
        rate[i] /= capacity[i]
    return rejected


@wp.kernel
def integrate_thermal(
    temperature: wp.array[wp.float64],
    power: wp.array[wp.float64],
    capacity: wp.array[wp.float64],
    radiation: wp.array[wp.float64],
    edges: wp.array2d[wp.float64],
    environment4: wp.float64,
    step: wp.float64,
    count: int,
    midpoint: wp.array[wp.float64],
    rate: wp.array[wp.float64],
    energy: wp.array[wp.float64],
):
    # One thread owns this tiny coupled network, avoiding cross-block barriers.
    # All substeps execute in one launch, rather than many host/GPU round trips.
    supplied = wp.float64(0.0)
    for i in range(25):
        supplied += power[i]
    for _ in range(count):
        thermal_rates(temperature, power, capacity, radiation, edges, environment4, rate)
        for i in range(25):
            midpoint[i] = temperature[i] + wp.float64(0.5) * step * rate[i]
        rejected = thermal_rates(midpoint, power, capacity, radiation, edges, environment4, rate)
        for i in range(25):
            temperature[i] += step * rate[i]
        energy[0] += step * supplied
        energy[1] += step * rejected


class ThermalNewton:
    """Integrate motor/chassis/wheel temperatures on a Warp CPU or CUDA device."""

    def __init__(self, output, settings, sky_temperature, device=None):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.device = wp.get_device(device)
        self.initial = float(settings["initial_temperature"])
        self.capacity = np.r_[
            np.tile([180.0, 250.0, 500.0, 350.0, 150.0], 4),
            35000.0,
            np.full(4, settings["wheel_mass"] * settings["wheel_specific_heat"]),
        ]
        r = np.asarray(settings["wheel_radius"], dtype=float)
        b = np.asarray(settings["wheel_width"], dtype=float)
        area = np.r_[np.tile([0.0, 0.0, 0.045, 0.025, 0.015], 4), 3.0, 2 * np.pi * r * b + 2 * np.pi * r * r]
        emissivity = np.r_[np.tile([0.0, 0.0, 0.85, 0.85, 0.8], 4), 0.8, np.full(4, settings["wheel_emissivity"])]
        solar_area = np.r_[np.tile([0.0, 0.0, 0.015, 0.008, 0.004], 4), 0.8, 2 * r * b]
        absorption = np.r_[np.full(21, 0.2), np.full(4, settings["wheel_absorptivity"])]
        self.solar = absorption * settings["solar_flux"] * solar_area
        self.radiation = emissivity * area * 5.670374419e-8
        self.environment4 = 0.5 * settings["ground_temperature"] ** 4 + 0.5 * sky_temperature**4
        edges = []
        for motor in range(4):
            base = 5 * motor
            for i, j, g in [(0, 2, 1.8), (1, 2, 0.8), (2, 3, 0.4), (2, 4, 0.5)]:
                edges.append((base + i, base + j, g))
            edges.extend(
                [
                    (base + 2, 20, 0.8),
                    (base + 3, 20, 0.3),
                    (base + 4, 20, 0.15),
                    (base + 3, 21 + motor, settings["wheel_drive_conductance"]),
                ]
            )
        self.edges = np.asarray(edges, dtype=float)
        self.degree = np.zeros(25)
        for i, j, g in edges:
            self.degree[i] += g
            self.degree[j] += g
        self.values = np.full(25, self.initial)
        self.time = 0.0
        self.closed = False
        self.history = []
        self.system_history = []
        self.last_response = {}
        self.max_step = 0.01
        self.temperature = wp.array(self.values, dtype=wp.float64, device=self.device)
        self.power = wp.zeros(25, dtype=wp.float64, device=self.device)
        self.capacity_device = wp.array(self.capacity, dtype=wp.float64, device=self.device)
        self.radiation_device = wp.array(self.radiation, dtype=wp.float64, device=self.device)
        self.edges_device = wp.array(self.edges, dtype=wp.float64, device=self.device)
        self.midpoint = wp.empty(25, dtype=wp.float64, device=self.device)
        self.rate = wp.empty(25, dtype=wp.float64, device=self.device)
        self.energy = wp.zeros(2, dtype=wp.float64, device=self.device)

    def step(self, dt, heat):
        if self.closed:
            raise RuntimeError("Thermal backend is closed")
        heat = np.asarray(heat, dtype=float)
        if not math.isfinite(dt) or dt <= 0 or heat.shape != (4, 5) or not np.isfinite(heat).all() or (heat < 0).any():
            raise ValueError("Expected positive finite dt and nonnegative finite heat with shape (4, 5)")
        power = np.r_[heat.ravel(), np.zeros(5)] + self.solar
        # Upper temperature bound ignores all outgoing radiation. Conductive
        # exchange cannot raise the hottest node above the network maximum.
        bound = self.values.max() + dt * np.max((power + self.radiation * self.environment4) / self.capacity)
        rate_bound = np.max((2 * self.degree + 4 * self.radiation * bound**3) / self.capacity)
        step_limit = min(self.max_step, 0.25 / max(rate_bound, 1e-30))
        count = max(1, math.ceil(dt / step_limit))
        if count > 1_000_000:
            raise ValueError(
                "Thermal interval/parameters require too many explicit substeps; reduce the interval or use MATLAB"
            )
        self.power.assign(power)
        wp.launch(
            integrate_thermal,
            dim=1,
            inputs=[
                self.temperature,
                self.power,
                self.capacity_device,
                self.radiation_device,
                self.edges_device,
                wp.float64(self.environment4),
                wp.float64(dt / count),
                count,
                self.midpoint,
                self.rate,
                self.energy,
            ],
            device=self.device,
        )
        self.values = self.temperature.numpy()
        energy = self.energy.numpy()
        if not np.isfinite(self.values).all() or (self.values <= 0).any():
            raise RuntimeError("Invalid local thermal state")
        self.time += dt
        stored = float(np.dot(self.capacity, self.values - self.initial))
        residual = float(energy[0] - energy[1] - stored)
        self.last_response = {
            "temperature": self.values[:20].tolist(),
            "chassis_temperature_K": float(self.values[20]),
            "wheel_temperature_K": self.values[21:].tolist(),
            "input_J": float(energy[0]),
            "rejected_J": float(energy[1]),
            "stored_J": stored,
            "balance_error_J": residual,
        }
        for wheel in range(4):
            self.history.append(
                [self.time, wheel + 1, *self.values[5 * wheel : 5 * wheel + 5], *heat[wheel], self.values[21 + wheel]]
            )
        self.system_history.append([self.time, self.values[20], *energy, stored, residual])
        return self.values[:20].reshape(4, 5).copy()

    def close(self):
        if self.closed:
            return
        names = [
            "time_s",
            "wheel_id",
            "winding_K",
            "rotor_K",
            "case_K",
            "gearbox_K",
            "driver_K",
            "copper_W",
            "iron_W",
            "case_heat_W",
            "gearbox_W",
            "driver_W",
            "wheel_K",
        ]
        system_names = ["time_s", "chassis_K", "input_J", "radiated_J", "stored_J", "balance_error_J"]
        for filename, header, rows in [
            ("thermal.csv", names, self.history),
            ("thermal_system.csv", system_names, self.system_history),
        ]:
            with (self.output / filename).open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(header)
                writer.writerows(rows)
        np.savez(
            self.output / "thermal.npz",
            history=np.asarray(self.history).reshape(-1, 13),
            system_history=np.asarray(self.system_history).reshape(-1, 6),
            temperature_K=self.values,
            capacity_J_K=self.capacity,
            edges=self.edges,
            radiation_W_K4=self.radiation,
            solar_W=self.solar,
            environment_K4=self.environment4,
        )
        self.closed = True
