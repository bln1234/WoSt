# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Walkin' Robin (SIGGRAPH 2024) + Walk on Decomposed Subdomains (SIGGRAPH 2026) GPU solvers in Newton."""

from .decomposed_solver import DecomposedRobinSolver
from .snch import RobinSNCH
from .solver import RobinWoStSolver

__all__ = ["DecomposedRobinSolver", "RobinSNCH", "RobinWoStSolver"]
