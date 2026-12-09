# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Device-resident four-wheel Bekker-Wong contact and equivalent DC drives."""

import math

import numpy as np
import warp as wp

from .thermal_friction import FRICTION_SECTORS


@wp.kernel
def contact_patch(
    q: wp.array[wp.transform],
    qd: wp.array[wp.spatial_vector],
    body_f: wp.array[wp.spatial_vector],
    wheel: int,
    slot: int,
    radius: float,
    width: float,
    nx: int,
    ny: int,
    spacing: float,
    pad: int,
    plastic: wp.array[float],
    yield_pressure: wp.array[float],
    shear: wp.array[wp.vec2],
    last_contact: wp.array[float],
    level: wp.array[float],
    pressure: wp.array[float],
    frame_wrench: wp.array2d[float],
    parameters: wp.array[float],
    clock: wp.array[float],
    offset: float,
    dt: float,
    initial: wp.array[float],
    weights: wp.array[float],
    removed: wp.array2d[float],
    wheel_rut: wp.array2d[float],
    volumes: wp.array2d[float],
    friction_energy: wp.array2d[float],
    ground_normals: wp.array[wp.vec3],
):
    u, v = wp.tid()
    removed[u, v] = 0.0
    center = wp.transform_get_translation(q[wheel])
    axle = wp.quat_rotate(wp.transform_get_rotation(q[wheel]), wp.vec3(0.0, 1.0, 0.0))
    ix = int(wp.floor(center[0] / spacing + 0.5 * float(nx - 1))) + u - pad
    iy = int(wp.floor(center[1] / spacing + 0.5 * float(ny - 1))) + v - pad
    if ix < 0 or ix >= nx or iy < 0 or iy >= ny:
        return
    cell = ix * ny + iy
    dx = (float(ix) - 0.5 * float(nx - 1)) * spacing - center[0]
    dy = (float(iy) - 0.5 * float(ny - 1)) * spacing - center[1]
    # Intersect a vertical terrain ray with the tilted, finite wheel cylinder.
    axial_xy = dx * axle[0] + dy * axle[1]
    aa = 1.0 - axle[2] * axle[2]
    bb = -2.0 * axial_xy * axle[2]
    cc = dx * dx + dy * dy - axial_xy * axial_xy - radius * radius
    discriminant = bb * bb - 4.0 * aa * cc
    if discriminant <= 0.0 or aa < 0.1:
        return
    dz = (-bb - wp.sqrt(discriminant)) / (2.0 * aa)
    if wp.abs(axial_xy + dz * axle[2]) > 0.5 * width:
        return
    bottom = center[2] + dz
    sinkage = initial[cell] - bottom
    pressure[cell] = 0.0
    if sinkage <= plastic[cell]:
        return
    # Bekker pressure-sinkage with elastic unloading/reloading and permanent rut.
    kc, kphi, exponent = parameters[0], parameters[1], parameters[2]
    cohesion, friction, shear_length = parameters[3], parameters[4], parameters[5]
    elastic, damping = parameters[6], parameters[7]
    normal = elastic * (sinkage - plastic[cell])
    old_plastic = plastic[cell]
    if normal > yield_pressure[cell]:
        normal = (kc / width + kphi) * wp.pow(sinkage, exponent)
        yield_pressure[cell] = normal
        plastic[cell] = wp.max(old_plastic, sinkage - normal / elastic)
    arm = wp.vec3(dx, dy, dz)
    velocity = qd[wheel]
    speed = wp.vec3(velocity[0], velocity[1], velocity[2]) + wp.cross(
        wp.vec3(velocity[3], velocity[4], velocity[5]), arm
    )
    ground_normal = wp.vec3(0.0, 0.0, 1.0)
    if ground_normals.shape[0] > 0:
        ground_normal = ground_normals[cell]
    normal_speed = wp.dot(speed, ground_normal)
    slip_speed = speed - normal_speed * ground_normal
    # Soil cannot pull on the wheel during unloading.
    normal = wp.max(0.0, normal - damping * normal_speed)
    time = clock[0] + offset
    displacement = shear[cell]
    if time - last_contact[cell] > 1.5 * dt:
        displacement = wp.vec2(0.0, 0.0)
    displacement += wp.vec2(slip_speed[0], slip_speed[1]) * dt
    shear[cell] = displacement
    last_contact[cell] = time
    # Reconstruct the vertical component of the shear displacement in the surface plane.
    shear_z = -(displacement[0] * ground_normal[0] + displacement[1] * ground_normal[1]) / ground_normal[2]
    shear_vector = wp.vec3(displacement[0], displacement[1], shear_z)
    distance = wp.length(shear_vector)
    tau = (cohesion + normal * friction) * (1.0 - wp.exp(-distance / shear_length))
    tangent = -shear_vector / wp.max(distance, 1.0e-12)
    shear_force = tangent * (tau * spacing * spacing)
    force = shear_force + ground_normal * (normal * spacing * spacing)
    # Soil is horizontally stationary. This estimates contact shear
    # dissipation, separately from drive losses and normal soil compaction.
    dissipated = wp.max(0.0, -wp.dot(shear_force, slip_speed)) * dt
    local = wp.quat_rotate_inv(wp.transform_get_rotation(q[wheel]), arm)
    angle = wp.atan2(local[2], local[0]) + wp.pi
    sector = wp.min(int(angle * float(FRICTION_SECTORS) / (2.0 * wp.pi)), FRICTION_SECTORS - 1)
    wp.atomic_add(friction_energy, slot, sector, dissipated)
    moment = wp.cross(arm, force)
    wp.atomic_add(body_f, wheel, wp.spatial_vector(force, moment))
    for k in range(3):
        wp.atomic_add(frame_wrench, slot, k, force[k])
        wp.atomic_add(frame_wrench, slot, k + 3, moment[k])
    pressure[cell] = normal
    depth = plastic[cell] - old_plastic
    level[cell] = initial[cell] - plastic[cell]
    wheel_rut[slot, cell] += depth
    volume = depth * weights[cell]
    removed[u, v] = volume
    wp.atomic_add(volumes, slot, 0, volume)


@wp.func
def berm_cell(center: wp.vec3, axle: wp.vec3, ix: int, iy: int, nx: int, ny: int, spacing: float, width: float, k: int):
    """Move a source node to one of three bands outside either wheel edge."""
    side = -1.0
    if k >= 3:
        side = 1.0
    dx = (float(ix) - 0.5 * float(nx - 1)) * spacing - center[0]
    dy = (float(iy) - 0.5 * float(ny - 1)) * spacing - center[1]
    lateral = dx * axle[0] + dy * axle[1]
    # Two-node clearance prevents rounded destinations from falling under the wheel.
    shift = side * (width * 0.5 + float(k % 3 + 2) * spacing) - lateral
    tx = int(wp.floor(float(ix) + axle[0] * shift / spacing + 0.5))
    ty = int(wp.floor(float(iy) + axle[1] * shift / spacing + 0.5))
    result = int(-1)
    if tx >= 0 and tx < nx and ty >= 0 and ty < ny:
        result = tx * ny + ty
    return result


@wp.kernel
def deposit_berms(
    q: wp.array[wp.transform],
    wheel: int,
    slot: int,
    nx: int,
    ny: int,
    spacing: float,
    width: float,
    pad: int,
    removed: wp.array2d[float],
    weights: wp.array[float],
    initial: wp.array[float],
    level: wp.array[float],
    volumes: wp.array2d[float],
):
    u, v = wp.tid()
    volume = removed[u, v]
    if volume <= 0.0:
        return
    center = wp.transform_get_translation(q[wheel])
    axis = wp.quat_rotate(wp.transform_get_rotation(q[wheel]), wp.vec3(0.0, 1.0, 0.0))
    axle = wp.normalize(wp.vec3(axis[0], axis[1], 0.0))
    ix = int(wp.floor(center[0] / spacing + 0.5 * float(nx - 1))) + u - pad
    iy = int(wp.floor(center[1] / spacing + 0.5 * float(ny - 1))) + v - pad
    count = int(0)
    for k in range(6):
        if berm_cell(center, axle, ix, iy, nx, ny, spacing, width, k) >= 0:
            count += 1
    if count == 0:
        wp.atomic_add(volumes, slot, 2, volume)
        return
    # Weight by the actual triangular mesh integral, including boundary nodes.
    for k in range(6):
        cell = berm_cell(center, axle, ix, iy, nx, ny, spacing, width, k)
        if cell >= 0:
            height = volume / (float(count) * weights[cell])
            wp.atomic_add(initial, cell, height)
            wp.atomic_add(level, cell, height)
    wp.atomic_add(volumes, slot, 1, volume)


@wp.kernel
def drive_motors(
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
    clock: wp.array[float],
    offset: float,
    dt: float,
):
    i = wp.tid()
    wheel = wheels[i]
    axle = wp.quat_rotate(wp.transform_get_rotation(q[wheel]), wp.vec3(0.0, 1.0, 0.0))
    wv, cv = qd[wheel], qd[chassis]
    omega = wp.dot(wp.vec3(wv[3] - cv[3], wv[4] - cv[4], wv[5] - cv[5]), axle)
    time = clock[0] + offset
    speed = omega * 80.0
    resistance = 0.8 * (1.0 + 0.00393 * (temperature[i, 0] - 293.15))
    # NASA: 36 V, 80:1, 0.25 hp per wheel. Electrical constants are estimates.
    kt = 0.035
    demand = target[0] * wp.clamp((time - 0.5) / 1.5, 0.0, 1.0)
    derating = wp.clamp((423.15 - temperature[i, 0]) / 30.0, 0.0, 1.0)
    limit = wp.min(10.0, 186.4 / wp.max(wp.abs(kt * speed), 0.01)) * derating
    requested = wp.clamp(18.0 * (demand - omega), -limit, limit)
    if time < 0.5:
        requested = 0.0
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
    driver = 0.02 * avg2
    if time >= 0.5:
        driver += 0.35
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
def terrain_vertices(level: wp.array[float], points: wp.array[wp.vec3], ny: int, nx: int, spacing: float):
    i = wp.tid()
    points[i] = wp.vec3(
        (float(i // ny) - 0.5 * float(nx - 1)) * spacing, (float(i % ny) - 0.5 * float(ny - 1)) * spacing, level[i]
    )


@wp.kernel
def terrain_appearance(
    level: wp.array[float], normals: wp.array[wp.vec3], texture: wp.array3d[wp.uint8], nx: int, ny: int, spacing: float
):
    i = wp.tid()
    x, y = i // ny, i % ny
    xm, xp = wp.max(x - 1, 0), wp.min(x + 1, nx - 1)
    ym, yp = wp.max(y - 1, 0), wp.min(y + 1, ny - 1)
    dx = (level[xp * ny + y] - level[xm * ny + y]) / (float(xp - xm) * spacing)
    dy = (level[x * ny + yp] - level[x * ny + ym]) / (float(yp - ym) * spacing)
    normals[i] = wp.normalize(wp.vec3(-dx, -dy, 1.0))
    # Real geometry is not exaggerated; albedo makes millimetre ruts readable.
    shade = 1.0 - 0.65 * wp.clamp(-level[i] / 0.01, 0.0, 1.0)
    shade += 0.15 * wp.clamp(level[i] / 0.01, 0.0, 1.0)
    shade *= 0.94 + 0.12 * float((x * 73 + y * 151) % 101) / 100.0
    texture[y, x, 0] = wp.uint8(wp.clamp(160.0 * shade, 0.0, 255.0))
    texture[y, x, 1] = wp.uint8(wp.clamp(155.0 * shade, 0.0, 255.0))
    texture[y, x, 2] = wp.uint8(wp.clamp(145.0 * shade, 0.0, 255.0))


@wp.kernel
def wheel_temperature_colors(
    temperature: wp.array2d[float],
    slots: wp.array[int],
    base: wp.array[wp.vec3],
    colors: wp.array[wp.vec3],
    initial_temperature: float,
    full_red_rise: float,
):
    shape = wp.tid()
    slot = slots[shape]
    color = base[shape]
    if slot >= 0:
        fraction = wp.clamp((temperature[slot, 0] - initial_temperature) / full_red_rise, 0.0, 1.0)
        color = color * (1.0 - fraction) + wp.vec3(1.0, 0.025, 0.01) * fraction
    colors[shape] = color


@wp.kernel
def rover_temperature_colors(
    temperature: wp.array[float],
    slots: wp.array[int],
    colors: wp.array[wp.vec3],
    center_temperature: float,
    half_range: float,
    chassis_half_range: float,
):
    """Map wheels to white-yellow-red and chassis to its original diverging scale."""
    shape = wp.tid()
    scale = half_range
    if slots[shape] == 4:
        scale = chassis_half_range
    offset = wp.clamp((temperature[slots[shape]] - center_temperature) / scale, -1.0, 1.0)
    neutral = wp.vec3(0.95, 0.95, 0.95)
    endpoint = wp.vec3(0.05, 0.2, 1.0)
    if offset >= 0.0:
        endpoint = wp.vec3(1.0, 0.05, 0.025)
    colors[shape] = neutral * (1.0 - wp.abs(offset)) + endpoint * wp.abs(offset)
    if slots[shape] != 4:
        heat = wp.clamp(offset, 0.0, 1.0)
        colors[shape] = wp.vec3(1.0, wp.min(1.0, 2.0 * (1.0 - heat)), wp.max(0.0, 1.0 - 2.0 * heat))
        if offset < 0.0:
            colors[shape] = wp.vec3(1.0) + offset * wp.vec3(0.95, 0.8, 0.0)


class RoverPhysics:
    """Share terrain memory across wheels; run identical Warp kernels on CPU/CUDA.

    Each wheel processes only a small moving square of terrain nodes. Wheel
    launches are sequential so shared rut history has no cross-wheel races.
    No device-to-host copies occur in a physics substep.
    """

    def __init__(self, soil, wheels, geometry, rpm, parameters):
        self.soil = soil
        self.wheel_ids = wheels
        self.geometry = geometry
        self.wheels = wp.array(wheels, dtype=int)
        self.parameters = wp.array(parameters, dtype=float)
        self.ground_normals = wp.empty(0, dtype=wp.vec3)
        size = soil.x.size
        self.plastic = wp.zeros(size, dtype=float)
        self.yield_pressure = wp.zeros(size, dtype=float)
        self.shear = wp.zeros(size, dtype=wp.vec2)
        self.last_contact = wp.full(size, -1.0, dtype=float)
        self.level = wp.zeros(size, dtype=float)
        self.initial = wp.zeros(size, dtype=float)
        self.weights = wp.array(soil.weights.ravel(), dtype=float)
        self.wheel_rut = wp.zeros((4, size), dtype=float)
        # Per wheel: removed, deposited, and unplaceable volume [m^3].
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
        self.target = wp.array([rpm * math.pi / 30], dtype=float)
        self.clock = wp.zeros(1, dtype=float)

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
            drive_motors,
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
                self.clock,
                offset,
                dt,
            ],
        )

    def update_mesh(self, points, normals, texture):
        nx, ny = self.soil.shape
        wp.launch(terrain_vertices, self.soil.x.size, inputs=[self.level, points, ny, nx, self.soil.spacing])
        wp.launch(
            terrain_appearance, self.soil.x.size, inputs=[self.level, normals, texture, nx, ny, self.soil.spacing]
        )
