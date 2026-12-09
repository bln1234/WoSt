# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Spatial neural proposal for Robin WoSt, fitted to independent uniform paths."""

import numpy as np


class NeuralGuide:
    """Learn trilinear features and a vMF mixture with the paper's two KL terms."""

    def __init__(self, points, seed):
        self.low = points.min(axis=0)
        self.extent = np.maximum(np.ptp(points, axis=0), 1e-8)
        self.rng = np.random.default_rng(seed)
        self.corners = np.array(list(np.ndindex(2, 2, 2)))
        self.grids = [self.rng.normal(0, 0.1, (r**3, 4)).astype(np.float32) for r in (4, 8, 16)]
        self.hidden = self.rng.normal(0, 0.2, (12, 24)).astype(np.float32)
        self.output = self.rng.normal(0, 0.1, (24, 41)).astype(np.float32)
        self.bias = np.zeros(41, dtype=np.float32)
        self.bias[:24] = self.rng.normal(size=24)
        self.bias[-1] = -2

    def _forward(self, points):
        coordinates = np.clip((points - self.low) / self.extent, 0, 1)
        features, lookups = [], []
        for grid, r in zip(self.grids, (4, 8, 16), strict=True):
            x = coordinates * (r - 1)
            base = np.minimum(x.astype(int), r - 2)
            corner = base[:, None] + self.corners
            index = (corner[..., 0] * r + corner[..., 1]) * r + corner[..., 2]
            frac = (x - base)[:, None]
            weight = np.prod(np.where(self.corners, frac, 1 - frac), axis=-1).astype(np.float32)
            features.append(np.sum(grid[index] * weight[..., None], axis=1))
            lookups.append((index, weight))
        features = np.concatenate(features, axis=1)
        hidden = np.tanh(features @ self.hidden)
        raw = hidden @ self.output + self.bias
        vectors = raw[:, :24].reshape(-1, 8, 3)
        norm = np.sqrt(np.sum(vectors**2, axis=-1, keepdims=True) + 1e-12)
        axis = vectors / norm
        concentration = 0.05 + 5.95 / (1 + np.exp(-np.clip(raw[:, 24:32], -20, 20)))
        weights = np.exp(raw[:, 32:40] - raw[:, 32:40].max(axis=1, keepdims=True))
        weights /= weights.sum(axis=1, keepdims=True)
        fraction = 0.5 / (1 + np.exp(-np.clip(raw[:, 40], -20, 20)))
        return axis, concentration, weights, fraction, norm, hidden, features, lookups

    @staticmethod
    def _ratios(dot, k):
        return 2 * k * np.exp(k * (dot - 1)) / -np.expm1(-2 * k)

    def train(self, points, directions, scores):
        """Fit both KL terms using samples from the uniform reference density."""
        total = scores.mean()
        if total <= 0:
            return False
        # Sample the pilot population without materializing features for every path.
        for _ in range(160):
            i = self.rng.integers(len(scores), size=256)
            axis, k, weight, c, norm, hidden, features, lookups = self._forward(points[i])
            direction = directions[i, None]
            dot = np.sum(axis * direction, axis=-1)
            ratio = self._ratios(dot, k)
            guide = np.sum(weight * ratio, axis=1)
            mixture = 1 - c + c * guide
            target = scores[i] / (total * len(i))
            scale = -target * (0.2 * c / mixture + 0.8 / guide)
            component = scale[:, None] * weight * ratio
            gradient = np.zeros((len(i), 41), dtype=np.float32)
            gradient[:, :24] = (
                (component * k)[..., None] * (direction - dot[..., None] * axis) / norm
            ).reshape(-1, 24)
            gradient[:, 24:32] = component * (
                1 / k + dot - 1 - 2 / np.expm1(2 * k)
            ) * (k - 0.05) * (6 - k) / 5.95
            gradient[:, 32:40] = scale[:, None] * weight * (ratio - guide[:, None])
            gradient[:, 40] = -0.2 * target * (guide - 1) / mixture * c * (1 - 2 * c)
            dh = (gradient @ self.output.T) * (1 - hidden**2)
            df = dh @ self.hidden.T
            rate = 0.07
            self.output -= rate * (hidden.T @ gradient)
            self.bias -= rate * gradient.sum(axis=0)
            self.hidden -= rate * (features.T @ dh)
            for j, (grid, (index, w)) in enumerate(zip(self.grids, lookups, strict=True)):
                np.add.at(grid, index, -rate * w[..., None] * df[:, None, 4 * j : 4 * j + 4])
        return True

    def sample(self, points):
        """Return directions and reference-to-proposal density ratios."""
        axis, k, weights, fraction, *_ = self._forward(points)
        n = len(points)
        rows = np.arange(n)
        component = np.minimum(np.sum(self.rng.random((n, 1)) > weights.cumsum(axis=1), axis=1), 7)
        use_guide = self.rng.random(n) < fraction
        center = axis[rows, component]
        concentration = k[rows, component]
        u = self.rng.random(n)
        cosine = 1 + np.log(u + (1 - u) * np.exp(-2 * concentration)) / concentration
        cosine = np.where(use_guide, cosine, 2 * u - 1)
        phi = 2 * np.pi * self.rng.random(n)
        helper = np.zeros_like(center)
        helper[:, 1] = np.abs(center[:, 2]) > 0.9
        helper[:, 2] = 1 - helper[:, 1]
        tangent = np.cross(helper, center)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        direction = cosine[:, None] * center + np.sqrt(np.maximum(0, 1 - cosine**2))[:, None] * (
            np.cos(phi)[:, None] * tangent + np.sin(phi)[:, None] * np.cross(center, tangent)
        )
        dot = np.sum(axis * direction[:, None], axis=-1)
        ratio = np.sum(weights * self._ratios(dot, k), axis=1)
        return direction.astype(np.float32), (1 / (1 - fraction + fraction * ratio)).astype(np.float32)
