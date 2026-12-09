# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Bekker-Wong GPU wheel-soil physics adapted for non-flat OmniLRS DEM and WASD differential drive."""

import math

import numpy as np
import warp as wp

from .rover_physics import contact_patch, deposit_berms, terrain_vertices
from .thermal_friction import FRICTION_SECTORS


@wp.kernel
def drive_motors_diff(
    q: wp.array[wp.transform],
    qd: wp.array[wp.spatial_vector],
    body_f: wp.array[wp.spatial_vector],
    wheels: wp.array[int],
    chassis: int,
    temperature: wp.array2d[float],
    current: wp.array[float],
    stats: wp.array2d[float],
    heat: wp.array2d[float],
    frame_heat: wp.array2d[float],
    total_heat: wp.array2d[float],
    target: wp.array[float],
    dt: float,
):
    """Per-wheel equivalent DC motor drive supporting independent left/right WASD targets."""
    i = wp.tid()
    wheel = wheels[i]
    axle = wp.quat_rotate(wp.transform_get_rotation(q[wheel]), wp.vec3(0.0, 1.0, 0.0))
    wv, cv = qd[wheel], qd[chassis]
    omega = wp.dot(wp.vec3(wv[3] - cv[3], wv[4] - cv[4], wv[5] - cv[5]), axle)
    speed = omega * 80.0
    resistance = 0.8 * (1.0 + 0.00393 * (temperature[i, 0] - 293.15))
    kt = 0.035
    demand = target[i]
    derating = wp.clamp((423.15 - temperature[i, 0]) / 30.0, 0.0, 1.0)
    limit = wp.min(14.0, 220.0 / wp.max(wp.abs(kt * speed), 0.01)) * derating
    requested = wp.clamp(22.0 * (demand - omega), -limit, limit)
    emf = kt * speed
    voltage = wp.clamp(emf + resistance * requested, -36.0, 36.0)
    decay = wp.exp(-resistance * dt / 0.006)
    equilibrium = (voltage - emf) / resistance
    a = current[i] - equilibrium
    current[i] = equilibrium + a * decay
    factor = 0.006 / (resistance * dt)
    avg = equilibrium + a * (1.0 - decay) * factor
    avg2 = equilibrium * equilibrium + 2.0 * equilibrium * a * (1.0 - decay) * factor
    avg2 += a * a * (1.0 - decay * decay) * factor * 0.5
    avg2 = wp.max(avg2, 0.0)
    electromagnetic = kt * avg * 80.0
    iron_torque = 0.000002 * speed * 80.0
    gear_torque = (0.08 + 0.12 * wp.abs(electromagnetic)) * wp.tanh(omega / 0.05)
    torque = electromagnetic - iron_torque - gear_torque
    driver = 0.02 * avg2 + 0.35
    heat[i, 0] = resistance * avg2
    heat[i, 1] = iron_torque * omega
    heat[i, 2] = 0.0
    heat[i, 3] = gear_torque * omega
    heat[i, 4] = driver
    for k in range(5):
        energy = heat[i, k] * dt
        frame_heat[i, k] += energy
        total_heat[i, k] += energy
    stats[i, 0] = current[i]
    stats[i, 1] = torque
    stats[i, 2] = omega
    stats[i, 3] = voltage
    stats[i, 4] = voltage * avg + driver
    stats[i, 5] += stats[i, 4] * dt
    stats[i, 6] = resistance
    moment = axle * torque
    wp.atomic_add(body_f, wheel, wp.spatial_vector(wp.vec3(0.0), moment))
    wp.atomic_add(body_f, chassis, wp.spatial_vector(wp.vec3(0.0), -moment))


@wp.kernel
def terrain_normals_dem(
    level: wp.array[float],
    normals: wp.array[wp.vec3],
    nx: int,
    ny: int,
    spacing: float,
):
    i = wp.tid()
    x, y = i // ny, i % ny
    xm, xp = wp.max(x - 1, 0), wp.min(x + 1, nx - 1)
    ym, yp = wp.max(y - 1, 0), wp.min(y + 1, ny - 1)
    dx = (level[xp * ny + y] - level[xm * ny + y]) / (float(xp - xm) * spacing)
    dy = (level[x * ny + yp] - level[x * ny + ym]) / (float(yp - ym) * spacing)
    normals[i] = wp.normalize(wp.vec3(-dx, -dy, 1.0))


class OmniLRSRoverPhysics:
    """Device-resident Bekker-Wong contact on a non-flat OmniLRS lunar DEM with 4-wheel WASD drive."""

    def __init__(self, soil, wheels, geometry, parameters):
        self.soil = soil
        self.wheel_ids = wheels
        self.geometry = geometry
        self.wheels = wp.array(wheels, dtype=int)
        self.parameters = wp.array(parameters, dtype=float)
        size = soil.x.size
        dem_flat = soil.initial.ravel().astype(np.float32)
        self.base_dem = wp.array(dem_flat, dtype=float)
        self.initial = wp.array(dem_flat.copy(), dtype=float)
        self.level = wp.array(dem_flat.copy(), dtype=float)
        self.ground_normals = wp.empty(size, dtype=wp.vec3)
        nx, ny = soil.shape
        wp.launch(terrain_normals_dem, size, inputs=[self.base_dem, self.ground_normals, nx, ny, soil.spacing])
        self.plastic = wp.zeros(size, dtype=float)
        self.yield_pressure = wp.zeros(size, dtype=float)
        self.shear = wp.zeros(size, dtype=wp.vec2)
        self.last_contact = wp.full(size, -1.0, dtype=float)
        self.weights = wp.array(soil.weights.ravel(), dtype=float)
        self.wheel_rut = wp.zeros((4, size), dtype=float)
        self.volumes = wp.zeros((4, 3), dtype=float)
        self.pads = [math.ceil(math.hypot(r, w / 2) / soil.spacing) + 2 for _, r, w in geometry]
        self.removed = [wp.zeros((2 * pad + 1, 2 * pad + 1), dtype=float) for pad in self.pads]
        self.pressure = wp.zeros(size, dtype=float)
        self.frame_wrench = wp.zeros((4, 6), dtype=float)
        self.friction_energy = wp.zeros((4, FRICTION_SECTORS), dtype=float)
        self.temperature = wp.array(np.full((4, 5), 293.15), dtype=float)
        self.current = wp.zeros(4, dtype=float)
        self.stats = wp.zeros((4, 7), dtype=float)
        self.heat = wp.zeros((4, 5), dtype=float)
        self.frame_heat = wp.zeros((4, 5), dtype=float)
        self.total_heat = wp.zeros((4, 5), dtype=float)
        self.target = wp.zeros(4, dtype=float)
        self.clock = wp.zeros(1, dtype=float)

    def reset_soil(self) -> None:
        wp.copy(self.initial, self.base_dem)
        wp.copy(self.level, self.base_dem)
        self.plastic.zero_()
        self.yield_pressure.zero_()
        self.shear.zero_()
        self.last_contact.fill_(-1.0)
        self.wheel_rut.zero_()
        self.volumes.zero_()
        self.pressure.zero_()
        self.frame_wrench.zero_()
        self.friction_energy.zero_()
        self.current.zero_()
        self.stats.zero_()
        self.heat.zero_()
        self.frame_heat.zero_()
        self.total_heat.zero_()

    def step(self, state, offset, dt):
        state.clear_forces()
        nx, ny = self.soil.shape
        for slot, (wheel, (_, radius, width)) in enumerate(zip(self.wheel_ids, self.geometry, strict=True)):
            pad = self.pads[slot]
            wp.launch(
                contact_patch,
                (2 * pad + 1, 2 * pad + 1),
                inputs=[
                    state.body_q,
                    state.body_qd,
                    state.body_f,
                    wheel,
                    slot,
                    radius,
                    width,
                    nx,
                    ny,
                    self.soil.spacing,
                    pad,
                    self.plastic,
                    self.yield_pressure,
                    self.shear,
                    self.last_contact,
                    self.level,
                    self.pressure,
                    self.frame_wrench,
                    self.parameters,
                    self.clock,
                    offset,
                    dt,
                    self.initial,
                    self.weights,
                    self.removed[slot],
                    self.wheel_rut,
                    self.volumes,
                    self.friction_energy,
                    self.ground_normals,
                ],
            )
            wp.launch(
                deposit_berms,
                (2 * pad + 1, 2 * pad + 1),
                inputs=[
                    state.body_q,
                    wheel,
                    slot,
                    nx,
                    ny,
                    self.soil.spacing,
                    width,
                    pad,
                    self.removed[slot],
                    self.weights,
                    self.initial,
                    self.level,
                    self.volumes,
                ],
            )
        wp.launch(
            drive_motors_diff,
            4,
            inputs=[
                state.body_q,
                state.body_qd,
                state.body_f,
                self.wheels,
                0,
                self.temperature,
                self.current,
                self.stats,
                self.heat,
                self.frame_heat,
                self.total_heat,
                self.target,
                dt,
            ],
        )

    def update_mesh(self, points, normals):
        nx, ny = self.soil.shape
        wp.launch(terrain_vertices, self.soil.x.size, inputs=[self.level, points, ny, nx, self.soil.spacing])
        wp.launch(
            terrain_normals_dem,
            self.soil.x.size,
            inputs=[self.level, normals, nx, ny, self.soil.spacing],
        )
