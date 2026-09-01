"""Small repeated PING simulations for comparing spatial covariance kernels."""
from __future__ import annotations

import gpflow
import numpy as np
import pandas as pd
from scipy.special import expit

from .baselines import _fit_gpr
from .evaluation import evaluate_predictions, stratified_train_test_indices
from .model import ZINCPINGConfig, ZINCPINGModel
from .prediction import predict_held_out
from .sampler import ZINCPINGSampler
from .synthetic import make_ping_simulation


def kernel(name: str, lengthscale: float):
    choices = {"RBF": gpflow.kernels.SquaredExponential, "Matern32": gpflow.kernels.Matern32,
               "Matern52": gpflow.kernels.Matern52}
    if name not in choices:
        raise ValueError("name must be RBF, Matern32, or Matern52")
    return choices[name](variance=1.0, lengthscales=lengthscale)


def _draw_ping(n: int, name: str, seed: int, factors: int = 3, lengthscale: float = .18):
    rng = np.random.default_rng(seed)
    x = np.linspace(0., 1., n)[:, None]
    ko, kp = kernel(name, lengthscale), kernel(name, lengthscale)
    Lo = np.linalg.cholesky(ko(x).numpy() + 1e-6*np.eye(n))
    Lp = np.linalg.cholesky(kp(x).numpy() + 1e-6*np.eye(n))
    eta = Lo @ rng.normal(size=n)
    pi = expit(eta)
    h = np.prod(np.stack([Lp @ rng.normal(size=n) for _ in range(factors)]), axis=0)
    mean = .03 + .7*h*h
    z = rng.binomial(1, pi) * rng.gamma(6., mean/6.)
    return x, z, ko, kp


def run_kernel_comparison(repetitions: int = 30, n: int = 100, draws: int = 150,
                          burnin: int = 150, seed: int = 2026) -> pd.DataFrame:
    """Compare GPR, M=1 ZIGP and M=3 ZINC--PING under three true kernels."""
    rows = []
    for kernel_index, name in enumerate(("RBF", "Matern32", "Matern52")):
        for rep in range(repetitions):
            x, z, ko, kp = _draw_ping(n, name, seed + 10_000*kernel_index + rep)
            train, test = stratified_train_test_indices(z > 0, n//5, seed + rep)
            gpr = np.maximum(_fit_gpr(x[train], z[train], x[test], .18, 75), 0.)
            rows.append({"Kernel": name, "Repeat": rep + 1, "Model": "GPR",
                         **evaluate_predictions(z[test], gpr, (gpr > 0).astype(float), gpr)})
            for factors, label in ((1, "ZIGP"), (3, "ZINC-PING (M=3)")):
                cfg = ZINCPINGConfig(num_ping_factors=factors, epsilon=.03)
                model = ZINCPINGModel(x[train], z[train], config=cfg,
                                      occurrence_kernel=kernel(name, .18), prevalence_kernel=kernel(name, .18))
                result = ZINCPINGSampler(model, seed=seed + rep, update_lengthscales=False).sample(draws, burnin)
                pred = predict_held_out(result, x[train], x[test], np.ones((len(test), 1)), ko, kp, cfg)
                rows.append({"Kernel": name, "Repeat": rep + 1, "Model": label,
                             **evaluate_predictions(z[test], pred["marginal_mean"], pred["occurrence_probability"], pred["prevalence_mean"])})
    return pd.DataFrame(rows)


def one_2d_ping_comparison(n: int = 144, draws: int = 300, burnin: int = 300, seed: int = 2026):
    """One matched 2-D PING data set and held-out predictions for M=1 versus M=3."""
    locations, X, response, truth = make_ping_simulation(n=n, num_ping_factors=3, zero_rate=.5, seed=seed)
    train, test = stratified_train_test_indices(response > 0, n//5, seed + 1)
    predictions = {}
    for factors, label in ((1, "ZIGP (M=1)"), (3, "ZINC-PING (M=3)")):
        cfg = ZINCPINGConfig(num_ping_factors=factors, epsilon=.03)
        ko, kp = gpflow.kernels.Matern12(lengthscales=.2), gpflow.kernels.Matern12(lengthscales=.2)
        model = ZINCPINGModel(locations[train], response[train], X[train], X[train], cfg, ko, kp)
        result = ZINCPINGSampler(model, seed=seed + factors, update_lengthscales=False).sample(draws, burnin)
        predictions[label] = predict_held_out(result, locations[train], locations[test], X[test], ko, kp, cfg)
    return locations, response, truth, train, test, predictions


def one_1d_kernel_fits(n: int = 100, draws: int = 200, burnin: int = 200, seed: int = 2026):
    """One fitted one-dimensional PING data set for each covariance kernel."""
    output = {}
    for index, name in enumerate(("RBF", "Matern32", "Matern52")):
        x, z, ko, kp = _draw_ping(n, name, seed + 10_000*index)
        train, test = stratified_train_test_indices(z > 0, n//5, seed + index)
        cfg = ZINCPINGConfig(num_ping_factors=3, epsilon=.03)
        model = ZINCPINGModel(x[train], z[train], config=cfg,
                              occurrence_kernel=kernel(name, .18), prevalence_kernel=kernel(name, .18))
        result = ZINCPINGSampler(model, seed=seed + index, update_lengthscales=False).sample(draws, burnin)
        train_fit = result.posterior_mean()
        test_fit = predict_held_out(result, x[train], x[test], np.ones((len(test), 1)), ko, kp, cfg)
        pi_hat, z_hat = np.empty(n), np.empty(n)
        pi_hat[train], pi_hat[test] = train_fit["occurrence_probability"], test_fit["occurrence_probability"]
        z_hat[train], z_hat[test] = train_fit["marginal_mean"], test_fit["marginal_mean"]
        output[name] = {"x": x[:, 0], "z": z, "train": train, "test": test,
                        "pi_hat": pi_hat, "z_hat": z_hat}
    return output
