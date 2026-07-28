"""Model state and likelihoods for the ZINC--PING spatial model.

GPflow supplies the covariance kernels.  The paper's non-Gaussian product
prior is sampled in whitened finite-dimensional coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import gpflow
import numpy as np
from scipy.special import expit, gammaln, gammainc


@dataclass(frozen=True)
class ZINCPINGConfig:
    """Fixed settings of a ZINC--PING chain."""

    num_ping_factors: int = 3
    epsilon: float = 0.02
    near_zero_cutoff: float = 0.15
    jitter: float = 1e-6

    def __post_init__(self) -> None:
        if self.num_ping_factors < 1:
            raise ValueError("num_ping_factors must be at least one")
        if self.epsilon <= 0 or self.near_zero_cutoff <= 0:
            raise ValueError("epsilon and near_zero_cutoff must be positive")


class ZINCPINGModel:
    """Exact finite-site version of the independent ZINC--PING model.

    Parameters are represented in the paper's whitened coordinates:
    ``w_o = L_o theta_o`` and ``u_j = L_p theta_j`` with standard-normal
    theta variables.  This makes elliptical slice sampling directly usable.
    """

    def __init__(
        self,
        locations: np.ndarray,
        response: np.ndarray,
        occurrence_covariates: Optional[np.ndarray] = None,
        config: Optional[ZINCPINGConfig] = None,
        occurrence_kernel: Optional[gpflow.kernels.Kernel] = None,
        prevalence_kernel: Optional[gpflow.kernels.Kernel] = None,
    ) -> None:
        self.config = config or ZINCPINGConfig()
        self.locations = np.asarray(locations, dtype=np.float64)
        self.response = np.asarray(response, dtype=np.float64).reshape(-1)
        if self.locations.ndim != 2:
            raise ValueError("locations must have shape (n, spatial_dimension)")
        if self.response.shape[0] != self.locations.shape[0]:
            raise ValueError("locations and response must contain the same n")
        if np.any(self.response < 0):
            raise ValueError("ZINC responses must be nonnegative")

        n = self.locations.shape[0]
        if occurrence_covariates is None:
            occurrence_covariates = np.ones((n, 1), dtype=np.float64)
        self.Xo = np.asarray(occurrence_covariates, dtype=np.float64)
        if self.Xo.ndim != 2 or self.Xo.shape[0] != n:
            raise ValueError("occurrence_covariates must have shape (n, p)")

        self.r = (self.response > 0).astype(np.float64)
        self.positive = self.r.astype(bool)
        self.occurrence_kernel = occurrence_kernel or gpflow.kernels.Matern32(
            variance=1.0, lengthscales=0.25
        )
        self.prevalence_kernel = prevalence_kernel or gpflow.kernels.Matern32(
            variance=1.0, lengthscales=0.25
        )
        gpflow.set_trainable(self.occurrence_kernel.variance, False)
        gpflow.set_trainable(self.prevalence_kernel.variance, False)

    @property
    def n(self) -> int:
        return self.locations.shape[0]

    @property
    def p(self) -> int:
        return self.Xo.shape[1]

    def kernel_cholesky(self, kernel: gpflow.kernels.Kernel) -> np.ndarray:
        """Evaluate a GPflow kernel and return its stabilized Cholesky factor."""
        covariance = kernel(self.locations).numpy()
        covariance = 0.5 * (covariance + covariance.T)
        return np.linalg.cholesky(
            covariance + self.config.jitter * np.eye(self.n)
        )

    def occurrence_log_likelihood(self, eta: np.ndarray) -> float:
        """Stable Bernoulli-logit log likelihood."""
        eta = np.asarray(eta, dtype=np.float64)
        return float(np.sum(self.r * eta - np.logaddexp(0.0, eta)))

    def prevalence_log_likelihood(
        self, mean: np.ndarray, alpha: float
    ) -> float:
        """Gamma log likelihood with shape alpha and mean ``mean``."""
        if alpha <= 0 or np.any(mean <= 0):
            return -np.inf
        z = self.response[self.positive]
        m = np.asarray(mean)[self.positive]
        return float(
            np.sum(
                alpha * np.log(alpha)
                - alpha * np.log(m)
                - gammaln(alpha)
                + (alpha - 1.0) * np.log(z)
                - alpha * z / m
            )
        )

    def posterior_quantities(
        self, eta: np.ndarray, mean: np.ndarray, alpha: float
    ) -> dict[str, np.ndarray]:
        """Return occurrence, prevalence and unconditional near-zero probability."""
        pi = expit(np.asarray(eta))
        m = np.asarray(mean)
        conditional_cdf = gammainc(
            alpha, alpha * self.config.near_zero_cutoff / m
        )
        return {
            "occurrence_probability": pi,
            "prevalence_mean": m,
            "near_zero_probability": pi * conditional_cdf,
            "marginal_mean": pi * m,
        }

