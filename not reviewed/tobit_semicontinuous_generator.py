"""Generate data from the NIMBLE semi-continuous spatial Tobit model.

This translates the supplied NIMBLE block into a simulator, not an MCMC
implementation.  ``dTobit(mu, nonzeroProb, tau2)`` is not a built-in NIMBLE
distribution, so this file uses the conventional hurdle-Tobit interpretation:
with probability ``nonzeroProb`` draw a Normal(mu, tau2) value truncated to
(0, infinity); otherwise return an exact zero.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import argparse

import numpy as np
from scipy.special import expit
from scipy.spatial.distance import cdist
from scipy.stats import truncnorm


@dataclass(frozen=True)
class SemiContinuousData:
    """One simulated data set and its latent quantities."""

    locations: np.ndarray
    x_occurrence: np.ndarray
    x_positive: np.ndarray
    response: np.ndarray
    occurrence: np.ndarray
    nonzero_probability: np.ndarray
    latent_positive_mean: np.ndarray
    occurrence_field: np.ndarray
    positive_field: np.ndarray
    covariance_occurrence: np.ndarray
    covariance_positive: np.ndarray


def exponential_covariance(locations: np.ndarray, phi: float, jitter: float = 1e-8) -> np.ndarray:
    """The expcov(dists, phi) used by the R/NIMBLE model."""
    if phi <= 0:
        raise ValueError("phi must be positive")
    distances = cdist(locations, locations)
    return np.exp(-distances / phi) + jitter * np.eye(len(locations))


def truncated_normal_positive(
    mu: np.ndarray, tau2: float, rng: np.random.Generator
) -> np.ndarray:
    """Draw N(mu, tau2) values conditional on being strictly positive.

    SciPy's implementation uses numerically stable tail calculations, which is
    important when a location's latent mean is far below zero.
    """
    if tau2 <= 0:
        raise ValueError("tau2 must be positive")
    sd = np.sqrt(tau2)
    return truncnorm.rvs(
        a=(-mu) / sd, b=np.inf, loc=mu, scale=sd,
        random_state=rng, size=np.asarray(mu).shape,
    )


def generate_semicontinuous_tobit(
    n: int = 1400,
    beta_occurrence: tuple[float, ...] = (1.0, 1.0),
    beta_positive: tuple[float, ...] = (0.0, 1.0),
    phi_occurrence: float = 0.2,
    phi_positive: float = 0.2,
    tau2: float = 0.1,
    seed: int | None = None,
) -> SemiContinuousData:
    """Generate the R model's spatial hurdle-Tobit observations.

    ``delta_O`` and ``delta_P`` are independent standard-normal vectors, and
    ``W = chol(covMat) @ delta`` implements the original whitened GP fields.
    The supplied defaults use an intercept plus one covariate in each part.
    """
    if n < 2:
        raise ValueError("n must be at least two")
    rng = np.random.default_rng(seed)
    beta_o = np.asarray(beta_occurrence, dtype=float)
    beta_p = np.asarray(beta_positive, dtype=float)
    x_occurrence = np.column_stack([np.ones(n), rng.normal(size=n)])
    x_positive = np.column_stack([np.ones(n), rng.normal(size=n)])
    if x_occurrence.shape[1] != len(beta_o) or x_positive.shape[1] != len(beta_p):
        raise ValueError("the supplied beta vectors must match the generated design matrices")

    locations = rng.uniform(0.0, 1.0, size=(n, 2))
    covariance_o = exponential_covariance(locations, phi_occurrence)
    covariance_p = exponential_covariance(locations, phi_positive)
    # NumPy's cholesky returns the lower-triangular factor L, matching
    # t(chol(covMat)) in R: covMat = L %*% t(L).
    chol_o = np.linalg.cholesky(covariance_o)
    chol_p = np.linalg.cholesky(covariance_p)
    w_o = chol_o @ rng.normal(size=n)
    w_p = chol_p @ rng.normal(size=n)

    xb_o = x_occurrence @ beta_o
    xb_p = x_positive @ beta_p
    probability = expit(xb_o + w_o)
    mu = xb_p + w_p
    occurrence = rng.binomial(1, probability)
    positive = truncated_normal_positive(mu, tau2, rng)
    response = occurrence * positive

    return SemiContinuousData(
        locations=locations,
        x_occurrence=x_occurrence,
        x_positive=x_positive,
        response=response,
        occurrence=occurrence,
        nonzero_probability=probability,
        latent_positive_mean=mu,
        occurrence_field=w_o,
        positive_field=w_p,
        covariance_occurrence=covariance_o,
        covariance_positive=covariance_p,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a spatial hurdle-Tobit data set.")
    parser.add_argument("--n", type=int, default=1400)
    parser.add_argument("--seed", type=int, default=20260904)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results" / "tobit_semicontinuous_data.npz")
    args = parser.parse_args()
    data = generate_semicontinuous_tobit(n=args.n, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        locations=data.locations,
        x_occurrence=data.x_occurrence,
        x_positive=data.x_positive,
        response=data.response,
        occurrence=data.occurrence,
        nonzero_probability=data.nonzero_probability,
        latent_positive_mean=data.latent_positive_mean,
        occurrence_field=data.occurrence_field,
        positive_field=data.positive_field,
    )
    print(f"Wrote {args.output}")
    print(f"Realized nonzero rate: {data.occurrence.mean():.3f}")
    print(f"All positive values strictly positive: {bool(np.all(data.response[data.occurrence == 1] > 0))}")


if __name__ == "__main__":
    main()
