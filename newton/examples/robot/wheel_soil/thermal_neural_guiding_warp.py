# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Warp implementation of the mesh neural direction proposal."""

import numpy as np
import warp as wp

from .thermal_guiding import guided_direction, vmf_ratio
from .thermal_neural_guiding import NeuralGuide

Features = wp.types.vector(length=12, dtype=float)
Hidden = wp.types.vector(length=24, dtype=float)
Output = wp.types.vector(length=41, dtype=float)
Components = wp.types.vector(length=8, dtype=float)
_HIDDEN_OFFSET = wp.constant(18688)
_OUTPUT_OFFSET = wp.constant(18976)
_BIAS_OFFSET = wp.constant(19960)


@wp.func
def grid_cell(position: wp.vec3, level: int):
    resolution = 4 << level
    coordinate = position * float(resolution - 1)
    base = wp.vec3i(
        wp.min(int(coordinate[0]), resolution - 2),
        wp.min(int(coordinate[1]), resolution - 2),
        wp.min(int(coordinate[2]), resolution - 2),
    )
    return base, coordinate - wp.vec3(float(base[0]), float(base[1]), float(base[2]))


@wp.func
def grid_corner(base: wp.vec3i, fraction: wp.vec3, level: int, corner: int):
    resolution = 4 << level
    offset = int(0)
    if level == 1:
        offset = 256
    elif level == 2:
        offset = 2304
    dx, dy, dz = (corner >> 2) & 1, (corner >> 1) & 1, corner & 1
    index = offset + 4 * (((base[0] + dx) * resolution + base[1] + dy) * resolution + base[2] + dz)
    weight = (
        wp.where(dx == 1, fraction[0], 1.0 - fraction[0])
        * wp.where(dy == 1, fraction[1], 1.0 - fraction[1])
        * wp.where(dz == 1, fraction[2], 1.0 - fraction[2])
    )
    return index, weight


@wp.func
def normalized_point(point: wp.vec3, low: wp.vec3, extent: wp.vec3):
    return wp.vec3(
        wp.clamp((point[0] - low[0]) / extent[0], 0.0, 1.0),
        wp.clamp((point[1] - low[1]) / extent[1], 0.0, 1.0),
        wp.clamp((point[2] - low[2]) / extent[2], 0.0, 1.0),
    )


@wp.func
def forward(position: wp.vec3, params: wp.array[float]):
    features = Features()
    hidden = Hidden()
    raw = Output()
    for level in range(3):
        base, fraction = grid_cell(position, level)
        for corner in range(8):
            index, weight = grid_corner(base, fraction, level, corner)
            for channel in range(4):
                features[4 * level + channel] += weight * params[index + channel]
    for j in range(24):
        value = float(0.0)
        for i in range(12):
            value += features[i] * params[_HIDDEN_OFFSET + i * 24 + j]
        hidden[j] = wp.tanh(value)
    for j in range(41):
        value = params[_BIAS_OFFSET + j]
        for i in range(24):
            value += hidden[i] * params[_OUTPUT_OFFSET + i * 41 + j]
        raw[j] = value
    return features, hidden, raw


@wp.func
def sigmoid(value: float):
    return 1.0 / (1.0 + wp.exp(-wp.clamp(value, -20.0, 20.0)))


@wp.func
def component_axis(raw: Output, j: int):
    return wp.vec3(raw[3 * j], raw[3 * j + 1], raw[3 * j + 2])


@wp.func
def unit_axis(vector: wp.vec3):
    if wp.length_sq(vector) < 1e-12:
        return wp.vec3(0.0, 0.0, 1.0)
    return wp.normalize(vector)


@wp.func
def component_weights(raw: Output):
    weights = Components()
    biggest = raw[32]
    for j in range(1, 8):
        biggest = wp.max(biggest, raw[32 + j])
    total = float(0.0)
    for j in range(8):
        weights[j] = wp.exp(raw[32 + j] - biggest)
        total += weights[j]
    return weights / total


@wp.func
def proposal_ratios(raw: Output, direction: wp.vec3):
    ratios = Components()
    for j in range(8):
        vector = component_axis(raw, j)
        axis = unit_axis(vector)
        k = 0.05 + 5.95 * sigmoid(raw[24 + j])
        ratios[j] = vmf_ratio(direction, axis, k)
    return ratios


@wp.kernel
def sample_proposals(
    positions: wp.array[wp.vec3],
    kinds: wp.array[int],
    params: wp.array[float],
    low: wp.vec3,
    extent: wp.vec3,
    rngs: wp.array[wp.uint32],
    directions: wp.array[wp.vec3],
    ratios: wp.array[float],
):
    i = wp.tid()
    if kinds[i] != -1:
        return
    _features, _hidden, raw = forward(normalized_point(positions[i], low, extent), params)
    rng = rngs[i]
    weights = component_weights(raw)
    fraction = 0.5 * sigmoid(raw[40])
    threshold = wp.randf(rng)
    cumulative = float(0.0)
    component = int(7)
    for j in range(8):
        cumulative += weights[j]
        if threshold < cumulative:
            component = j
            break
    axis = unit_axis(component_axis(raw, component))
    k = 0.05 + 5.95 * sigmoid(raw[24 + component])
    direction, rng = guided_direction(rng, wp.vec4(axis[0], axis[1], axis[2], k), fraction)
    guide = wp.dot(weights, proposal_ratios(raw, direction))
    directions[i] = direction
    ratios[i] = 1.0 / (1.0 - fraction + fraction * guide)
    rngs[i] = rng


@wp.kernel
def collect_scores(
    chosen: wp.array[int],
    kinds: wp.array[int],
    solar: wp.array[float],
    motor: wp.array[wp.vec4],
    solar_scale: float,
    temperature_difference: float,
    scores: wp.array[float],
    total: wp.array[float],
):
    i = wp.tid()
    path = chosen[i]
    score = solar_scale * solar[path]
    if kinds[path] == 0:
        score += temperature_difference
    elif kinds[path] == 1:
        score += 0.25
    energy = motor[path]
    for j in range(4):
        score += wp.abs(energy[j])
    scores[i] = score
    wp.atomic_add(total, 0, score)


@wp.kernel
def training_gradient(
    queries: wp.array[wp.vec3],
    directions: wp.array[wp.vec3],
    chosen: wp.array[int],
    scores: wp.array[float],
    total: wp.array[float],
    samples: int,
    low: wp.vec3,
    extent: wp.vec3,
    seed: int,
    params: wp.array[float],
    gradient: wp.array[float],
):
    if total[0] <= 0.0:
        return
    i = wp.tid()
    rng = wp.rand_init(seed, i)
    record = wp.randi(rng, 0, chosen.shape[0])
    path = chosen[record]
    position = normalized_point(queries[path // samples], low, extent)
    direction = directions[path]
    features, hidden, raw = forward(position, params)
    weights = component_weights(raw)
    ratios = proposal_ratios(raw, direction)
    guide = wp.dot(weights, ratios)
    c = 0.5 * sigmoid(raw[40])
    mixture = 1.0 - c + c * guide
    target = scores[record] * float(chosen.shape[0]) / (total[0] * 256.0)
    scale = -target * (0.2 * c / mixture + 0.8 / guide)
    draw = Output()
    for j in range(8):
        vector = component_axis(raw, j)
        norm = wp.length(vector)
        axis = unit_axis(vector)
        cosine = wp.dot(axis, direction)
        k = 0.05 + 5.95 * sigmoid(raw[24 + j])
        component = scale * weights[j] * ratios[j]
        daxis = wp.vec3(0.0)
        if norm >= 1e-6:
            daxis = component * k * (direction - cosine * axis) / norm
        for channel in range(3):
            draw[3 * j + channel] = daxis[channel]
        draw[24 + j] = (
            component * (1.0 / k + cosine - 1.0 - 2.0 / (wp.exp(2.0 * k) - 1.0)) * (k - 0.05) * (6.0 - k) / 5.95
        )
        draw[32 + j] = scale * weights[j] * (ratios[j] - guide)
    draw[40] = -0.2 * target * (guide - 1.0) / mixture * c * (1.0 - 2.0 * c)
    dfeatures = Features()
    for j in range(41):
        wp.atomic_add(gradient, _BIAS_OFFSET + j, draw[j])
    for i in range(24):
        dhidden = float(0.0)
        for j in range(41):
            index = _OUTPUT_OFFSET + i * 41 + j
            wp.atomic_add(gradient, index, hidden[i] * draw[j])
            dhidden += params[index] * draw[j]
        dhidden *= 1.0 - hidden[i] * hidden[i]
        for j in range(12):
            index = _HIDDEN_OFFSET + j * 24 + i
            wp.atomic_add(gradient, index, features[j] * dhidden)
            dfeatures[j] += params[index] * dhidden
    for level in range(3):
        base, fraction = grid_cell(position, level)
        for corner in range(8):
            index, weight = grid_corner(base, fraction, level, corner)
            for channel in range(4):
                wp.atomic_add(gradient, index + channel, weight * dfeatures[level * 4 + channel])


@wp.kernel
def update_parameters(params: wp.array[float], gradient: wp.array[float]):
    i = wp.tid()
    params[i] -= 0.07 * gradient[i]
    gradient[i] = 0.0


@wp.kernel
def count_finished(kinds: wp.array[int], finished: wp.array[int]):
    if kinds[wp.tid()] >= 0:
        wp.atomic_add(finished, wp.tid() % finished.shape[0], 1)


class WarpNeuralGuide:
    """Keep pilot scoring, neural training, and per-jump proposals on the device."""

    def __init__(self, points, seed, device):
        self.device = device
        self.seed = seed
        initial = NeuralGuide(points, seed)
        self.low = wp.vec3(*initial.low)
        self.extent = wp.vec3(*initial.extent)
        tensors = [*initial.grids, initial.hidden, initial.output, initial.bias]
        self.params = wp.array(np.concatenate([tensor.ravel() for tensor in tensors]), dtype=float, device=device)

    def train(self, queries, directions, kinds, solar, motor, samples, solar_scale, temperature_difference):
        # Select record IDs on the host once. Path records and all optimization
        # state stay on the device.
        rng = np.random.default_rng(self.seed)
        count = min(kinds.size, 65536)
        chosen = wp.array(rng.choice(kinds.size, count, replace=False).astype(np.int32), dtype=int, device=self.device)
        scores = wp.empty(count, dtype=float, device=self.device)
        total = wp.zeros(1, dtype=float, device=self.device)
        wp.launch(
            collect_scores,
            count,
            inputs=[chosen, kinds, solar, motor, solar_scale, temperature_difference, scores, total],
            device=self.device,
        )
        if total.numpy()[0] <= 0.0:
            return False
        gradient = wp.zeros_like(self.params)
        for step in range(160):
            wp.launch(
                training_gradient,
                256,
                inputs=[
                    queries,
                    directions,
                    chosen,
                    scores,
                    total,
                    samples,
                    self.low,
                    self.extent,
                    self.seed + step,
                    self.params,
                    gradient,
                ],
                device=self.device,
            )
            wp.launch(update_parameters, self.params.size, inputs=[self.params, gradient], device=self.device)
        return True

    def sample(self, positions, kinds, rng, directions, ratios):
        wp.launch(
            sample_proposals,
            positions.size,
            inputs=[positions, kinds, self.params, self.low, self.extent, rng, directions, ratios],
            device=self.device,
        )
