"""Posterior prediction at held-out spatial locations."""

from __future__ import annotations

import gpflow
import numpy as np
from scipy.special import expit, gammainc, ndtr

from .model import ZINCPINGConfig
from .sampler import MCMCResult


def _conditional_gp_mean(
    kernel: gpflow.kernels.Kernel,
    train_locations: np.ndarray,
    test_locations: np.ndarray,
    train_field: np.ndarray,
    jitter: float,
) -> np.ndarray:
    """E[f(test) | f(train)] for a zero-mean GP."""
    Ktt = kernel(train_locations).numpy()
    Ktt = 0.5 * (Ktt + Ktt.T) + jitter * np.eye(len(train_locations))
    Kst = kernel(test_locations, train_locations).numpy()
    return Kst @ np.linalg.solve(Ktt, train_field.T)


def _conditional_gp_mean_and_variance(
    kernel, train_locations, test_locations, train_field, jitter
):
    Ktt = kernel(train_locations).numpy()
    Ktt = 0.5*(Ktt+Ktt.T) + jitter*np.eye(len(train_locations))
    Kst = kernel(test_locations, train_locations).numpy()
    solved = np.linalg.solve(Ktt, train_field.T)
    mean = Kst @ solved
    solved_cross = np.linalg.solve(Ktt, Kst.T)
    variance = np.maximum(np.diag(kernel(test_locations).numpy()) - np.sum(Kst*solved_cross.T, axis=1), 0.0)
    return mean, variance


def _conditional_operator(kernel, train_locations, test_locations, jitter):
    """Cache A=K_*n K_nn^-1 and the conditional marginal variance."""
    Ktt = kernel(train_locations).numpy()
    Ktt = 0.5*(Ktt+Ktt.T) + jitter*np.eye(len(train_locations))
    Kst = kernel(test_locations, train_locations).numpy()
    solved_cross = np.linalg.solve(Ktt, Kst.T)
    operator = solved_cross.T
    variance = np.maximum(
        np.diag(kernel(test_locations).numpy()) - np.sum(Kst*operator, axis=1), 0.0
    )
    return operator, variance


def predict_held_out(
    result: MCMCResult,
    train_locations: np.ndarray,
    test_locations: np.ndarray,
    test_covariates: np.ndarray,
    occurrence_kernel: gpflow.kernels.Kernel,
    prevalence_kernel: gpflow.kernels.Kernel,
    config: ZINCPINGConfig,
    predictive_samples: int = 16,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Predict posterior quantities using conditional GP means per draw.

    Kernel hyperparameters should be fixed for this compact benchmark. When
    lengthscales vary by draw, prediction must rebuild kernels draw by draw.
    """
    n_draws = len(result.alpha)
    n_test = len(test_locations)
    pi_draws = np.empty((n_draws, n_test))
    m_draws = np.empty((n_draws, n_test))
    near_draws = np.empty((n_draws, n_test))
    marginal_draws = np.empty((n_draws, n_test))

    occurrence_operator, _ = _conditional_operator(
        occurrence_kernel, train_locations, test_locations, config.jitter
    )
    prevalence_operator, factor_variance = _conditional_operator(
        prevalence_kernel, train_locations, test_locations, config.jitter
    )
    occurrence_test = (occurrence_operator @ result.occurrence_field.T).T
    for draw in range(n_draws):
        factor_mean = (prevalence_operator @ result.ping_factors[draw].T).T
        h_test = np.prod(factor_mean, axis=0)
        if config.positive_likelihood == "lognormal":
            expected_h2 = np.prod(factor_mean**2 + factor_variance[None, :], axis=0)
            m = np.exp(test_covariates @ result.beta_p[draw]) * (
                config.epsilon + result.sigma2_p[draw]*expected_h2
            )
            latent_mu = np.log(m) - 0.5*config.lognormal_tau2
        else:
            m = config.epsilon + result.sigma2_p[draw] * h_test**2
        eta = (
            test_covariates @ result.beta_o[draw]
            + result.tau_o[draw] * occurrence_test[draw]
        )
        pi = expit(eta)
        pi_draws[draw] = pi
        m_draws[draw] = m
        marginal_draws[draw] = pi * m
        if config.positive_likelihood == "lognormal":
            near_draws[draw] = pi*ndtr((np.log(config.near_zero_cutoff)-latent_mu)/np.sqrt(config.lognormal_tau2))
        else:
            near_draws[draw] = pi*gammainc(result.alpha[draw], result.alpha[draw]*config.near_zero_cutoff/m)
    return {
        "occurrence_probability_draws": pi_draws,
        "prevalence_mean_draws": m_draws,
        "near_zero_probability_draws": near_draws,
        "marginal_mean_draws": marginal_draws,
        "occurrence_probability": pi_draws.mean(axis=0),
        "prevalence_mean": m_draws.mean(axis=0),
        "near_zero_probability": near_draws.mean(axis=0),
        "marginal_mean": marginal_draws.mean(axis=0),
    }
