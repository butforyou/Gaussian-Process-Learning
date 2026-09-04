"""Data generators and scoring rules for the paper's Section 3 experiments.

This module is intentionally dependency-light so the simulation protocol can be
audited independently of any particular sampler or baseline implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, gammainc, ndtr
from scipy.spatial.distance import cdist


NEAR_ZERO_CUTOFF = 0.15


def _exp_covariance(locations: np.ndarray, phi: float = 0.2) -> np.ndarray:
    """Unit-variance exponential covariance with a small numerical jitter."""
    return np.exp(-cdist(locations, locations) / phi) + 1e-8 * np.eye(len(locations))


def _locations_and_split(rng: np.random.Generator, n_train: int, n_test: int):
    """Generate the disjoint S_train and S_test locations jointly."""
    locations = rng.uniform(0.0, 1.0, size=(n_train + n_test, 2))
    return locations[:n_train], locations[n_train:]


def _auc(labels: np.ndarray, scores: np.ndarray) -> float:
    positive, negative = scores[labels == 1], scores[labels == 0]
    if not len(positive) or not len(negative):
        return float("nan")
    difference = positive[:, None] - negative[None, :]
    return float(np.mean(difference > 0) + 0.5 * np.mean(difference == 0))


def _auprc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Average precision, equivalent to a step-wise PR-area convention."""
    total_positive = int(labels.sum())
    if total_positive == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    sorted_labels = labels[order]
    precision = np.cumsum(sorted_labels) / np.arange(1, len(labels) + 1)
    return float(np.sum(precision * sorted_labels) / total_positive)


@dataclass(frozen=True)
class Section3Data:
    name: str
    train_locations: np.ndarray
    test_locations: np.ndarray
    train_X: np.ndarray
    test_X: np.ndarray
    train_response: np.ndarray
    test_response: np.ndarray
    truth: dict[str, np.ndarray | float | int]


def simulation_i(
    zero_rate: float,
    true_order: int,
    seed: int,
    n_train: int = 1000,
    n_test: int = 400,
) -> Section3Data:
    """Section 3.1: ZINC--PING--Gamma experiment exactly as specified."""
    if zero_rate not in {0.30, 0.70} or true_order not in {1, 3}:
        raise ValueError("zero_rate must be 0.30/0.70 and true_order must be 1/3")
    rng = np.random.default_rng(seed)
    train_s, test_s = _locations_and_split(rng, n_train, n_test)
    locations = np.vstack([train_s, test_s])
    n_total = len(locations)
    x = rng.normal(size=n_total)
    X = np.column_stack([np.ones(n_total), x])
    beta_o = np.array([1.16 if zero_rate == 0.30 else -1.16, 1.0])
    L = np.linalg.cholesky(_exp_covariance(locations))
    w_o = L @ rng.normal(size=n_total)
    pi = expit(X @ beta_o + w_o)
    factors = np.stack([L @ rng.normal(size=n_total) for _ in range(true_order)])
    h = np.prod(factors, axis=0)
    epsilon, sigma2, alpha = 0.05, 1.0, 4.0
    prevalence_mean = epsilon + sigma2 * h**2
    occurrence = rng.binomial(1, pi)
    positive = rng.gamma(shape=alpha, scale=prevalence_mean / alpha)
    response = occurrence * positive
    near_zero = pi * gammainc(alpha, alpha * NEAR_ZERO_CUTOFF / prevalence_mean)
    split = slice(0, n_train), slice(n_train, None)
    truth: dict[str, np.ndarray | float | int] = {
        "pi": pi[split[1]], "prevalence_mean": prevalence_mean[split[1]],
        "marginal_mean": (pi * prevalence_mean)[split[1]],
        "near_zero_probability": near_zero[split[1]], "zero_rate": zero_rate,
        "true_order": true_order, "alpha": alpha,
        "realized_zero_rate": float(np.mean(response == 0)),
    }
    return Section3Data(
        f"sim1_zero={zero_rate:.2f}_M={true_order}", train_s, test_s,
        X[split[0]], X[split[1]], response[split[0]], response[split[1]], truth,
    )


def simulation_ii(
    rho: float,
    seed: int,
    n_train: int = 1000,
    n_test: int = 400,
) -> Section3Data:
    """Section 3.2: hurdle-lognormal robustness experiment exactly as specified."""
    if rho not in {0.0, 0.7}:
        raise ValueError("rho must be 0.0 or 0.7")
    rng = np.random.default_rng(seed)
    train_s, test_s = _locations_and_split(rng, n_train, n_test)
    locations = np.vstack([train_s, test_s])
    n_total = len(locations)
    X = rng.normal(size=(n_total, 2))
    L = np.linalg.cholesky(_exp_covariance(locations))
    standard_o, standard_p = rng.normal(size=n_total), rng.normal(size=n_total)
    w_o = L @ standard_o
    w_p = L @ (rho * standard_o + np.sqrt(1.0 - rho**2) * standard_p)
    beta_o = np.array([1.0, 1.0])
    pi = expit(X @ beta_o + w_o)
    tau2, mu_p = 0.1, 0.0
    positive = np.exp(mu_p + w_p + rng.normal(scale=np.sqrt(tau2), size=n_total))
    occurrence = rng.binomial(1, pi)
    response = occurrence * positive
    prevalence_mean = np.exp(mu_p + w_p + tau2 / 2)
    near_zero = pi * ndtr((np.log(NEAR_ZERO_CUTOFF) - mu_p - w_p) / np.sqrt(tau2))
    split = slice(0, n_train), slice(n_train, None)
    truth: dict[str, np.ndarray | float | int] = {
        "pi": pi[split[1]], "prevalence_mean": prevalence_mean[split[1]],
        "marginal_mean": (pi * prevalence_mean)[split[1]],
        "near_zero_probability": near_zero[split[1]], "rho": rho,
        "tau2": tau2, "realized_zero_rate": float(np.mean(response == 0)),
    }
    return Section3Data(
        f"sim2_rho={rho:.1f}", train_s, test_s, X[split[0]], X[split[1]],
        response[split[0]], response[split[1]], truth,
    )


def evaluate_predictions(
    observed: np.ndarray,
    occurrence_probability: np.ndarray,
    prevalence_mean: np.ndarray | None,
    marginal_mean: np.ndarray,
    near_zero_probability: np.ndarray | None = None,
    cutoff: float = NEAR_ZERO_CUTOFF,
) -> dict[str, float]:
    """Paper-aligned held-out metrics; undefined estimands are reported as NaN."""
    z = np.asarray(observed, dtype=float)
    pi = np.clip(np.asarray(occurrence_probability, dtype=float), 1e-12, 1 - 1e-12)
    mu = np.asarray(marginal_mean, dtype=float)
    labels = (z > 0).astype(int)
    predicted = (pi >= 0.5).astype(int)
    tp = np.sum((labels == 1) & (predicted == 1))
    fp = np.sum((labels == 0) & (predicted == 1))
    fn = np.sum((labels == 1) & (predicted == 0))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    metrics = {
        "RMSEall": float(np.sqrt(np.mean((z - mu) ** 2))),
        "MAEall": float(np.mean(np.abs(z - mu))),
        "AUROC": _auc(labels, pi), "AUPRC": _auprc(labels, pi),
        "BSo": float(np.mean((labels - pi) ** 2)),
        "LSo": float(-np.mean(labels * np.log(pi) + (1 - labels) * np.log(1 - pi))),
        "F1": float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0,
        "Accuracy": float(np.mean(labels == predicted)),
        "RMSEplus": float("nan"), "MAEplus": float("nan"),
        "RMSEpi": float("nan"), "RMSEm": float("nan"), "RMSEq": float("nan"),
        "BSNZ": float("nan"), "LSNZ": float("nan"),
    }
    positive = labels.astype(bool)
    if prevalence_mean is not None and np.any(positive):
        m = np.asarray(prevalence_mean, dtype=float)
        metrics["RMSEplus"] = float(np.sqrt(np.mean((z[positive] - m[positive]) ** 2)))
        metrics["MAEplus"] = float(np.mean(np.abs(z[positive] - m[positive])))
    if near_zero_probability is not None:
        q = np.clip(np.asarray(near_zero_probability, dtype=float), 1e-12, 1 - 1e-12)
        event = ((z > 0) & (z <= cutoff)).astype(int)
        metrics["BSNZ"] = float(np.mean((event - q) ** 2))
        metrics["LSNZ"] = float(-np.mean(event * np.log(q) + (1 - event) * np.log(1 - q)))
    return metrics


def oracle_metrics(data: Section3Data) -> dict[str, float]:
    """A generator sanity check, not a fitted-model result."""
    truth = data.truth
    metrics = evaluate_predictions(
        data.test_response, truth["pi"], truth["prevalence_mean"],
        truth["marginal_mean"], truth["near_zero_probability"],
    )
    metrics["RMSEpi"] = float(np.sqrt(np.mean((truth["pi"] - truth["pi"]) ** 2)))
    metrics["RMSEm"] = float(np.sqrt(np.mean((truth["prevalence_mean"] - truth["prevalence_mean"]) ** 2)))
    metrics["RMSEq"] = float(np.sqrt(np.mean((truth["near_zero_probability"] - truth["near_zero_probability"]) ** 2)))
    return metrics
