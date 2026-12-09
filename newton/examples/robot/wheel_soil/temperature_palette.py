# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Temperature colors shared by uniform and spatial wheel visualization."""

import numpy as np


def wheel_heat_colors(temperature, initial_temperature, temperature_rise):
    """Map cooling to blue and heating through white, yellow and red."""
    signed = np.clip((np.asarray(temperature) - initial_temperature) / temperature_rise, -1.0, 1.0)
    fraction = np.maximum(signed, 0.0)
    warm = np.stack(
        (np.ones_like(fraction), np.minimum(1.0, 2.0 * (1.0 - fraction)), np.maximum(0.0, 1.0 - 2.0 * fraction)),
        axis=-1,
    )
    cold = 1.0 + np.minimum(signed, 0.0)[..., None] * np.array([0.95, 0.8, 0.0])
    return np.where((signed < 0)[..., None], cold, warm)
