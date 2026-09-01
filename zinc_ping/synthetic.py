"""Small reproducible spatial data generators."""

from __future__ import annotations

import numpy as np
from scipy.special import expit
from scipy.optimize import brentq
from scipy.spatial.distance import cdist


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


def _exponential_covariance(locations: np.ndarray, phi: float) -> np.ndarray:
    distance = cdist(locations, locations)
    return np.exp(-distance / phi) + 1e-8 * np.eye(len(locations))


def make_ping_simulation(
    n: int = 180,
    num_ping_factors: int = 3,
    phi_o: float = 0.2,
    phi_p: float = 0.2,
    beta_o: tuple[float, float] = (0.0, 0.0),
    epsilon: float = 0.03,
    sigma2_p: float = 0.7,
    alpha: float = 6.0,
    zero_rate: float | None = None,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray | float]]:
    """Draw one unfiltered simulation exactly from the ZINC--PING model."""
    if n < 10 or num_ping_factors < 1:
        raise ValueError("n must be >= 10 and num_ping_factors >= 1")
    rng = np.random.default_rng(seed)
    locations = rng.uniform(0.0, 1.0, size=(n, 2))
    covariate = rng.normal(size=n)
    X = np.column_stack([np.ones(n), covariate])
    Lo = np.linalg.cholesky(_exponential_covariance(locations, phi_o))
    Lp = np.linalg.cholesky(_exponential_covariance(locations, phi_p))
    occurrence_field = Lo @ rng.normal(size=n)
    def field_shape(values: np.ndarray) -> tuple[float, float]:
        centered = values - values.mean()
        variance = np.mean(centered**2)
        kurtosis = np.mean(centered**4) / variance**2 - 3.0 if variance > 0 else 0.0
        tail_ratio = np.quantile(values, 0.99) / max(np.median(values), 1e-12)
        return float(kurtosis), float(tail_ratio)

    factors = np.stack(
        [Lp @ rng.normal(size=n) for _ in range(num_ping_factors)]
    )
    h = np.prod(factors, axis=0)
    latent_kurtosis, latent_tail_ratio = field_shape(h**2)
    prevalence_mean = epsilon + sigma2_p * h**2
    eta = X @ np.asarray(beta_o) + occurrence_field
    occurrence_intercept = 0.0
    if zero_rate is not None:
        if not 0.0 < zero_rate < 1.0:
            raise ValueError("zero_rate must lie between zero and one")
        occurrence_intercept = brentq(
            lambda intercept: expit(intercept + eta).mean() - (1.0-zero_rate),
            -30.0, 30.0,
        )
        eta = occurrence_intercept + eta
    pi = expit(eta)
    occurrence = rng.binomial(1, pi)
    positive = rng.gamma(shape=alpha, scale=prevalence_mean / alpha)
    response = occurrence * positive
    truth = {
        "pi": pi,
        "prevalence_mean": prevalence_mean,
        "marginal_mean": pi * prevalence_mean,
        "occurrence": occurrence,
        "alpha": alpha,
        "epsilon": epsilon,
        "sigma2_p": sigma2_p,
        "phi_o": phi_o,
        "phi_p": phi_p,
        "ping_factors": factors,
        "occurrence_field": occurrence_field,
        "target_zero_rate": zero_rate,
        "realized_zero_rate": float(np.mean(response == 0)),
        "occurrence_intercept": occurrence_intercept,
        "latent_excess_kurtosis": latent_kurtosis,
        "latent_tail_ratio": latent_tail_ratio,
    }
    return locations, X, response, truth


def make_lee_haran_semicontinuous(
    n_total: int = 1400,
    rho: float = 0.7,
    phi_o: float = 0.2,
    phi_p: float = 0.2,
    tau2: float = 0.1,
    beta_o: tuple[float, float] = (1.0, 1.0),
    beta_p: tuple[float, float] = (1.0, 1.0),
    zero_rate: float = 0.5,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray | float]]:
    """Lee--Haran hurdle-lognormal semi-continuous simulation setting.

    Matérn nu=0.5 and unit marginal variances give exponential covariance
    matrices. Correlated standard innovations produce
    Cov(W_o, W_p) = rho * L_o @ L_p.T exactly.
    """
    if n_total < 10 or not -1.0 <= rho <= 1.0 or tau2 <= 0:
        raise ValueError("invalid Lee--Haran simulation parameters")
    if not 0.0 < zero_rate < 1.0:
        raise ValueError("zero_rate must lie between zero and one")
    rng = np.random.default_rng(seed)
    locations = rng.uniform(0.0, 1.0, size=(n_total, 2))
    X = rng.normal(size=(n_total, 2))
    Lo = np.linalg.cholesky(_exponential_covariance(locations, phi_o))
    Lp = np.linalg.cholesky(_exponential_covariance(locations, phi_p))
    z_o = rng.normal(size=n_total)
    z_p = rho * z_o + np.sqrt(1.0 - rho**2) * rng.normal(size=n_total)
    w_o, w_p = Lo @ z_o, Lp @ z_p
    occurrence_score = X @ np.asarray(beta_o) + w_o
    occurrence_intercept = brentq(
        lambda intercept: expit(intercept + occurrence_score).mean()
        - (1.0 - zero_rate),
        -30.0,
        30.0,
    )
    pi = expit(occurrence_intercept + occurrence_score)
    mu = X @ np.asarray(beta_p) + w_p
    occurrence = rng.binomial(1, pi)
    positive = np.exp(mu + rng.normal(scale=np.sqrt(tau2), size=n_total))
    response = occurrence * positive
    prevalence_mean = np.exp(mu + 0.5 * tau2)
    truth = {
        "pi": pi,
        "mu": mu,
        "prevalence_mean": prevalence_mean,
        "marginal_mean": pi * prevalence_mean,
        "occurrence": occurrence,
        "rho": rho,
        "phi_o": phi_o,
        "phi_p": phi_p,
        "tau2": tau2,
        "beta_o": np.asarray(beta_o),
        "beta_p": np.asarray(beta_p),
        "target_zero_rate": zero_rate,
        "realized_zero_rate": float(np.mean(response == 0)),
        "occurrence_intercept": occurrence_intercept,
        "occurrence_field": w_o,
        "prevalence_field": w_p,
    }
    return locations, X, response, truth
