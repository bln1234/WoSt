# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""CUDA contact and drive kernels for the straight wheel-soil test rig."""

import numpy as np
import warp as wp

from newton.examples.robot.wheel_soil.scm import TIRE, SoilGrid


@wp.kernel
def _reset(bounds: wp.array[wp.int32], wrench: wp.array[float], nx: int, ny: int):
    bounds[0] = nx
    bounds[1] = -1
    bounds[2] = ny
    bounds[3] = -1
    for k in range(6):
        wrench[k] = 0.0


@wp.kernel
def _detect(
    q: wp.array[wp.transform],
    wheel: int,
    x: wp.array[float],
    y: wp.array[float],
    level: wp.array[float],
    hits: wp.array[wp.int32],
    bounds: wp.array[wp.int32],
    ny: int,
    radius: float,
    width: float,
):
    tid = wp.tid()
    center = wp.transform_get_translation(q[wheel])
    dx = x[tid] - center[0]
    bottom = center[2] - wp.sqrt(wp.max(radius * radius - dx * dx, 0.0))
    hit = wp.abs(dx) < radius and wp.abs(y[tid] - center[1]) <= width * 0.5
    hit = hit and bottom <= level[tid] + 0.1 and bottom >= level[tid] - 0.4
    hits[tid] = 0
    if hit:
        hits[tid] = 1
        i = tid // ny
        j = tid % ny
        wp.atomic_min(bounds, 0, i)
        wp.atomic_max(bounds, 1, i)
        wp.atomic_min(bounds, 2, j)
        wp.atomic_max(bounds, 3, j)


@wp.kernel
def _contact(
    q: wp.array[wp.transform],
    qd: wp.array[wp.spatial_vector],
    wheel: int,
    x: wp.array[float],
    y: wp.array[float],
    level: wp.array[float],
    initial: wp.array[float],
    plastic: wp.array[float],
    yield_pressure: wp.array[float],
    shear: wp.array[float],
    pressure_out: wp.array[float],
    hits: wp.array[wp.int32],
    bounds: wp.array[wp.int32],
    delta: wp.array[float],
    wrench: wp.array[float],
    ny: int,
    spacing: float,
    radius: float,
    kc: float,
    kphi: float,
    exponent: float,
    cohesion: float,
    friction_tan: float,
    shear_length: float,
    elastic: float,
    damping: float,
    dt: float,
):
    tid = wp.tid()
    delta[tid] = 0.0
    pressure_out[tid] = 0.0
    if hits[tid] == 0:
        return
    center = wp.transform_get_translation(q[wheel])
    dx = x[tid] - center[0]
    bottom = center[2] - wp.sqrt(wp.max(radius * radius - dx * dx, 0.0))
    sinkage = initial[tid] - bottom
    if sinkage - plastic[tid] < 0.0:
        return
    # The rectangular extent matches the single, straight contact patch used
    # by this rig. CPU SCM retains the exact convex-hull patch width.
    length = float(bounds[1] - bounds[0]) * spacing
    width = float(bounds[3] - bounds[2]) * spacing
    inverse_width = 0.0
    if length > 0.0 and width > 0.0:
        inverse_width = (length + width) / (length * width)
    old_level = level[tid]
    arm = wp.vec3(x[tid] - center[0], y[tid] - center[1], old_level - center[2])
    v = qd[wheel]
    linear = wp.vec3(v[0], v[1], v[2])
    angular = wp.vec3(v[3], v[4], v[5])
    speed = linear + wp.cross(angular, arm)
    trial = elastic * (sinkage - plastic[tid])
    normal = trial
    if trial > yield_pressure[tid]:
        normal = (inverse_width * kc + kphi) * wp.pow(wp.max(sinkage, 0.0), exponent)
        yield_pressure[tid] = normal
        plastic[tid] = sinkage - normal / elastic
    normal -= speed[2] * damping
    distance = shear[tid] + wp.sqrt(speed[0] * speed[0] + speed[1] * speed[1]) * dt
    shear[tid] = distance
    tau = (cohesion + normal * friction_tan) * (1.0 - wp.exp(-distance / shear_length))
    tangent = wp.vec3(-speed[0], -speed[1], 0.0)
    tangent /= wp.max(wp.length(tangent), 1.0e-30)
    force = (tangent * tau + wp.vec3(0.0, 0.0, normal)) * (spacing * spacing)
    moment = wp.cross(arm, force)
    for k in range(3):
        wp.atomic_add(wrench, k, force[k])
        wp.atomic_add(wrench, k + 3, moment[k])
    pressure_out[tid] = normal
    level[tid] = bottom
    delta[tid] = old_level - bottom


@wp.kernel
def _deposit(
    level: wp.array[float],
    initial: wp.array[float],
    delta: wp.array[float],
    weights: wp.array[float],
    volume: wp.array[float],
    ny: int,
    left0: int,
    right0: int,
):
    i = wp.tid()
    base = i * ny
    row_volume = float(0.0)
    for j in range(ny):
        row_volume += delta[base + j] * weights[base + j]
    if wp.abs(row_volume) <= 1.0e-18:
        return
    left_weight = weights[base + left0] + weights[base + left0 + 1] + weights[base + left0 + 2]
    right_weight = weights[base + right0] + weights[base + right0 + 1] + weights[base + right0 + 2]
    for k in range(3):
        li = base + left0 + k
        ri = base + right0 + k
        left_height = row_volume / (2.0 * left_weight)
        right_height = row_volume / (2.0 * right_weight)
        level[li] += left_height
        initial[li] += left_height
        level[ri] += right_height
        initial[ri] += right_height
    wp.atomic_add(volume, 0, row_volume)


@wp.kernel
def _motor(
    qd: wp.array[wp.spatial_vector],
    wheel: int,
    temperature: wp.array[float],
    current: wp.array[float],
    stats: wp.array[float],
    heat: wp.array[float],
    frame_heat: wp.array[float],
    total_heat: wp.array[float],
    target: float,
    frame_time: wp.array[float],
    offset: float,
    dt: float,
):
    time = frame_time[0] + offset
    omega = qd[wheel][4]
    motor_speed = omega * 50.0
    resistance = 0.35 * (1.0 + 0.00393 * (temperature[0] - 293.15))
    demand = target * wp.clamp((time - 0.5) / 1.0, 0.0, 1.0)
    requested = 0.0
    if time >= 0.5:
        requested = wp.clamp(45.0 * (demand - omega), -80.0, 80.0)
    emf = 0.14 * motor_speed
    voltage = wp.clamp(emf + resistance * requested, -48.0, 48.0)
    decay = wp.exp(-resistance * dt / 0.003)
    old = current[0]
    equilibrium = (voltage - emf) / resistance
    current[0] = equilibrium + (old - equilibrium) * decay
    a = old - equilibrium
    average_i = equilibrium + a * (1.0 - decay) * 0.003 / (resistance * dt)
    average_i2 = equilibrium * equilibrium + 2.0 * equilibrium * a * (1.0 - decay) * 0.003 / (resistance * dt)
    average_i2 += a * a * (1.0 - decay * decay) * 0.003 / (2.0 * resistance * dt)
    torque_em = 0.14 * average_i * 50.0
    torque_iron = 0.00004 * motor_speed * 50.0
    torque_bearing = 0.15 * wp.tanh(omega / 0.1)
    torque_gear = 0.12 * wp.abs(torque_em) * wp.tanh(omega / 0.1)
    torque = torque_em - torque_iron - torque_bearing - torque_gear
    copper = resistance * wp.max(average_i2, 0.0)
    iron = torque_iron * omega
    gearbox = (torque_bearing + torque_gear) * omega
    driver = 0.0
    if time >= 0.5:
        driver = 0.015 * wp.max(average_i2, 0.0) + 0.5
    heat[0] = copper
    heat[1] = iron
    heat[2] = 0.0
    heat[3] = gearbox
    heat[4] = driver
    for k in range(5):
        frame_heat[k] += heat[k] * dt
        total_heat[k] += heat[k] * dt
    bus_power = voltage * average_i + driver
    stats[0] = voltage
    stats[1] = bus_power
    stats[2] = torque
    stats[3] += bus_power * dt
    stats[4] = resistance


@wp.kernel
def _apply(
    body_f: wp.array[wp.spatial_vector],
    wrench: wp.array[float],
    stats: wp.array[float],
    frame_wrench: wp.array[float],
    wheel: int,
):
    torque = stats[2]
    body_f[wheel] = wp.spatial_vector(wrench[0], wrench[1], wrench[2], wrench[3], wrench[4] + torque, wrench[5])
    body_f[1] = wp.spatial_vector(0.0, 0.0, 0.0, 0.0, -torque, 0.0)
    for k in range(6):
        frame_wrench[k] += wrench[k]


class GPUSimulation:
    """Keep the wheel-soil contact, motor, and force buffers on CUDA."""

    def __init__(self, soil: SoilGrid, wheel: int, target_rpm: float, device):
        self.device = device
        self.soil = soil
        self.wheel = wheel
        self.nx, self.ny = soil.shape
        self.size = soil.x.size
        self.x = wp.array(soil.x.ravel(), dtype=float, device=device)
        self.y = wp.array(soil.y.ravel(), dtype=float, device=device)
        self.level = wp.array(soil.level.ravel(), dtype=float, device=device)
        self.initial = wp.array(soil.initial.ravel(), dtype=float, device=device)
        self.plastic = wp.array(soil.plastic.ravel(), dtype=float, device=device)
        self.yield_pressure = wp.array(soil.yield_pressure.ravel(), dtype=float, device=device)
        self.shear = wp.array(soil.shear.ravel(), dtype=float, device=device)
        self.pressure = wp.zeros(self.size, dtype=float, device=device)
        self.weights = wp.array(soil.weights.ravel(), dtype=float, device=device)
        self.hits = wp.zeros(self.size, dtype=wp.int32, device=device)
        self.bounds = wp.zeros(4, dtype=wp.int32, device=device)
        self.delta = wp.zeros(self.size, dtype=float, device=device)
        self.wrench = wp.zeros(6, dtype=float, device=device)
        self.frame_wrench = wp.zeros(6, dtype=float, device=device)
        self.volume = wp.zeros(1, dtype=float, device=device)
        self.current = wp.zeros(1, dtype=float, device=device)
        self.frame_time = wp.zeros(1, dtype=float, device=device)
        self.temperature = wp.array(np.full(5, 293.15), dtype=float, device=device)
        self.stats = wp.zeros(5, dtype=float, device=device)
        self.heat = wp.zeros(5, dtype=float, device=device)
        self.frame_heat = wp.zeros(5, dtype=float, device=device)
        self.total_heat = wp.zeros(5, dtype=float, device=device)
        self.target = target_rpm * 2.0 * np.pi / 60.0
        side_left = np.flatnonzero(soil.y[0] < -TIRE["Width"] / 2)[-3:]
        side_right = np.flatnonzero(soil.y[0] > TIRE["Width"] / 2)[:3]
        self.left0, self.right0 = int(side_left[0]), int(side_right[0])

    def step(self, state, offset: float, dt: float):
        wp.launch(_reset, 1, inputs=[self.bounds, self.wrench, self.nx, self.ny], device=self.device)
        wp.launch(
            _detect,
            self.size,
            inputs=[
                state.body_q,
                self.wheel,
                self.x,
                self.y,
                self.level,
                self.hits,
                self.bounds,
                self.ny,
                TIRE["Radius"],
                TIRE["Width"],
            ],
            device=self.device,
        )
        p = self.soil.p
        wp.launch(
            _contact,
            self.size,
            inputs=[
                state.body_q,
                state.body_qd,
                self.wheel,
                self.x,
                self.y,
                self.level,
                self.initial,
                self.plastic,
                self.yield_pressure,
                self.shear,
                self.pressure,
                self.hits,
                self.bounds,
                self.delta,
                self.wrench,
                self.ny,
                self.soil.spacing,
                TIRE["Radius"],
                p.kc,
                p.kphi,
                p.n,
                p.cohesion,
                np.tan(np.deg2rad(p.friction_deg)),
                p.shear_length,
                max(p.elastic, p.kphi),
                p.damping,
                dt,
            ],
            device=self.device,
        )
        if self.soil.bulldozing:
            wp.launch(
                _deposit,
                self.nx,
                inputs=[
                    self.level,
                    self.initial,
                    self.delta,
                    self.weights,
                    self.volume,
                    self.ny,
                    self.left0,
                    self.right0,
                ],
                device=self.device,
            )
        wp.launch(
            _motor,
            1,
            inputs=[
                state.body_qd,
                self.wheel,
                self.temperature,
                self.current,
                self.stats,
                self.heat,
                self.frame_heat,
                self.total_heat,
                self.target,
                self.frame_time,
                offset,
                dt,
            ],
            device=self.device,
        )
        state.clear_forces()
        wp.launch(
            _apply, 1, inputs=[state.body_f, self.wrench, self.stats, self.frame_wrench, self.wheel], device=self.device
        )

    def end_frame(self, substeps: int):
        result = (
            self.frame_wrench.numpy() / substeps,
            self.frame_heat.numpy(),
            self.heat.numpy(),
            self.stats.numpy(),
            float(self.current.numpy()[0]),
        )
        self.frame_wrench.zero_()
        self.frame_heat.zero_()
        return result

    def sync_soil(self):
        self.soil.level[:] = self.level.numpy().reshape(self.soil.shape)
        volume = float(self.volume.numpy()[0])
        self.soil.displaced_volume = volume
        self.soil.deposited_volume = volume

    def sync_final(self):
        self.sync_soil()
        for name in ("plastic", "shear", "pressure", "yield_pressure", "initial"):
            getattr(self.soil, name)[:] = getattr(self, name).numpy().reshape(self.soil.shape)
