# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Pilot-trained first-direction vMF guiding, adapted from Huang et al. (2025).

This is a query-cache representation, not the paper's neural field. Production
walks are independent of pilot walks. Uniform mixture support and exact density
ratios preserve the original walk expectation, including Robin/volume events.
"""

import numpy as np
import warp as wp


@wp.func
def vmf_ratio(direction: wp.vec3, axis: wp.vec3, concentration: float):
    # Density relative to 1/(4*pi), evaluated without exp(+k).
    return (
        2.0
        * concentration
        * wp.exp(concentration * (wp.dot(axis, direction) - 1.0))
        / (1.0 - wp.exp(-2.0 * concentration))
    )


@wp.func
def guided_direction(rng: wp.uint32, lobe: wp.vec4, fraction: float):
    direction = wp.sample_unit_sphere_surface(rng)
    if fraction > 0.0 and wp.randf(rng) < fraction:
        axis = wp.vec3(lobe[0], lobe[1], lobe[2])
        k = lobe[3]
        u = wp.randf(rng)
        cosine = 1.0 + wp.log(wp.max(1.0e-30, u + (1.0 - u) * wp.exp(-2.0 * k))) / k
        phi = 2.0 * wp.pi * wp.randf(rng)
        helper = wp.vec3(0.0, 0.0, 1.0)
        if wp.abs(axis[2]) > 0.9:
            helper = wp.vec3(0.0, 1.0, 0.0)
        tangent = wp.normalize(wp.cross(helper, axis))
        bitangent = wp.cross(axis, tangent)
        sine = wp.sqrt(wp.max(0.0, 1.0 - cosine * cosine))
        direction = cosine * axis + sine * (wp.cos(phi) * tangent + wp.sin(phi) * bitangent)
    return direction, rng


def fit_guides(directions, scores):
    """Fit one vMF lobe per query and select its mixture weight on held-out pilots.

    Args:
        directions: Uniform first directions, shape [queries, samples, 3].
        scores: Nonnegative pilot contribution magnitudes, shape [queries, samples].

    Returns:
        Axis/concentration vectors and guided mixture fractions per query.
    """
    directions = np.asarray(directions, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    if directions.shape != (*scores.shape, 3) or scores.shape[1] < 16:
        raise ValueError("Guiding requires at least 16 pilot paths per query")
    if not np.isfinite(scores).all() or np.any(scores < 0) or not np.isfinite(directions).all():
        raise ValueError("Pilot directions and nonnegative scores must be finite")
    split = scores.shape[1] // 2
    mass = scores[:, :split].sum(axis=1)
    moment = np.einsum("ns,nsc->nc", scores[:, :split], directions[:, :split])
    norm = np.linalg.norm(moment, axis=1)
    axis = moment / np.maximum(norm[:, None], 1e-30)
    axis[norm < 1e-20] = [0, 0, 1]
    # Shrink noisy pilot moments and bound concentration to avoid narrow lobes.
    resultant = np.clip(norm / np.maximum(mass, 1e-30) * 0.75, 0, 0.8)
    k = np.clip(resultant * (3 - resultant**2) / (1 - resultant**2), 0.05, 4.0)
    dot = np.einsum("nsc,nc->ns", directions[:, split:], axis)
    ratio = 2 * k[:, None] * np.exp(k[:, None] * (dot - 1)) / (-np.expm1(-2 * k[:, None]))
    square = scores[:, split:] ** 2
    best = square.mean(axis=1)
    fraction = np.zeros(len(scores))
    for candidate in (0.125, 0.25, 0.5):
        objective = (square / (1 - candidate + candidate * ratio)).mean(axis=1)
        improve = objective < best * 0.98
        fraction[improve] = candidate
        best[improve] = objective[improve]
    fraction[(mass == 0) | (norm < 1e-20)] = 0
    return np.column_stack((axis, k)).astype(np.float32), fraction.astype(np.float32)
