"""Small reproducible spatial data generators."""

from __future__ import annotations

import numpy as np


def make_spatial_demo(
    n_side: int = 9, seed: int = 7
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Generate a classic regular-grid hurdle/Gamma spatial example."""
    if n_side < 3:
        raise ValueError("n_side must be at least three")
    rng = np.random.default_rng(seed)
    axis = np.linspace(0.0, 1.0, n_side)
    x1, x2 = np.meshgrid(axis, axis)
    locations = np.column_stack([x1.ravel(), x2.ravel()])
    eta = (
        -0.5
        + 2.2 * np.exp(-((locations[:, 0] - 0.3) ** 2 + (locations[:, 1] - 0.7) ** 2) / 0.08)
        - 1.3 * np.exp(-((locations[:, 0] - 0.8) ** 2 + (locations[:, 1] - 0.25) ** 2) / 0.04)
    )
    pi = 1.0 / (1.0 + np.exp(-eta))
    h = (
        1.5 * np.sin(2 * np.pi * locations[:, 0])
        * np.cos(np.pi * locations[:, 1])
    )
    mean = 0.03 + 0.65 * h**2
    present = rng.binomial(1, pi)
    alpha = 5.0
    positive = rng.gamma(shape=alpha, scale=mean / alpha)
    response = present * positive
    truth = {"pi": pi, "mean": mean, "near_zero_cutoff": np.array(0.15)}
    return locations, response, truth

