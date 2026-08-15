"""Plots used by the simulation notebook."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def plot_spatial_panels(
    locations: np.ndarray,
    panels: list[tuple[np.ndarray, str]],
    columns: int = 3,
):
    rows = int(np.ceil(len(panels) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(4.6 * columns, 4 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (values, title) in zip(axes, panels):
        image = ax.scatter(
            locations[:, 0], locations[:, 1], c=values, s=30, cmap="viridis"
        )
        ax.set_title(title)
        ax.set_aspect("equal")
        fig.colorbar(image, ax=ax, shrink=0.75)
    for ax in axes[len(panels) :]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def plot_mcmc_traces(result):
    traces = [
        (result.alpha, r"$\alpha$"),
        (result.tau_o, r"$\tau_o$"),
        (result.sigma2_p, r"$\sigma_p^2$"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.2))
    for ax, (values, label) in zip(axes, traces):
        ax.plot(values, linewidth=0.8)
        ax.set_title(label)
        ax.set_xlabel("retained draw")
    fig.tight_layout()
    return fig

