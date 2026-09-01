"""Repeated simulation benchmarks for PING versus a single Gaussian process."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import gpflow
import numpy as np

from .evaluation import evaluate_predictions, stratified_train_test_indices
from .model import ZINCPINGConfig, ZINCPINGModel
from .prediction import predict_held_out
from .sampler import ZINCPINGSampler
from .synthetic import make_lee_haran_semicontinuous, make_ping_simulation
from .baselines import fit_classical_baselines


@dataclass(frozen=True)
class SimulationScenario:
    """One Lee--Haran semi-continuous data-generating setting."""

    name: str
    rho: float = 0.7
    tau2: float = 0.1
    epsilon: float = 0.03
    phi_o: float = 0.2
    phi_p: float = 0.2
    sample_size: int | None = None
    zero_rate: float = 0.5
    data_family: str = "lee_haran_lognormal"
    true_factors: int = 3
    gamma_alpha: float = 6.0
    sigma2_p: float = 0.7


def shape_diagnostics(
    truth: np.ndarray, estimate: np.ndarray, tail_fraction: float = 0.1
) -> dict[str, float]:
    """Measure recovery of the peak, tail and near-zero part of a surface.

    The diagnostics are evaluated against the *latent positive mean*, not the
    noisy response, so they specifically test whether a prior can recover the
    PING surface shape.
    """
    truth = np.asarray(truth, dtype=float).reshape(-1)
    estimate = np.asarray(estimate, dtype=float).reshape(-1)
    if truth.shape != estimate.shape or len(truth) < 4:
        raise ValueError("truth and estimate must have the same non-trivial shape")
    if not 0.0 < tail_fraction < 0.5:
        raise ValueError("tail_fraction must lie between zero and one half")

    def excess_kurtosis(values: np.ndarray) -> float:
        centered = values - values.mean()
        variance = np.mean(centered**2)
        return float(np.mean(centered**4) / variance**2 - 3.0) if variance > 0 else 0.0

    high_cut = np.quantile(truth, 1.0 - tail_fraction)
    low_cut = np.quantile(truth, tail_fraction)
    true_high = truth >= high_cut
    estimated_high = estimate >= np.quantile(estimate, 1.0 - tail_fraction)
    intersection = np.sum(true_high & estimated_high)
    union = np.sum(true_high | estimated_high)
    q95_truth = float(np.quantile(truth, 0.95))
    q95_estimate = float(np.quantile(estimate, 0.95))
    return {
        "Surface_RMSE": float(np.sqrt(np.mean((truth - estimate) ** 2))),
        "Tail_RMSE": float(np.sqrt(np.mean((truth[true_high] - estimate[true_high]) ** 2))),
        "Peak_Jaccard": float(intersection / union) if union else 1.0,
        "Q95_Ratio": q95_estimate / q95_truth if q95_truth > 0 else np.nan,
        "NearZero_Mass_Error": float(
            abs(np.mean(estimate <= low_cut) - np.mean(truth <= low_cut))
        ),
        "Excess_Kurtosis_Truth": excess_kurtosis(truth),
        "Excess_Kurtosis_Estimate": excess_kurtosis(estimate),
        "Kurtosis_Error": abs(excess_kurtosis(estimate) - excess_kurtosis(truth)),
    }


def fit_one_model(
    locations: np.ndarray,
    X: np.ndarray,
    response: np.ndarray,
    train_index: np.ndarray,
    test_index: np.ndarray,
    fitted_factors: int,
    epsilon: float,
    phi_o: float,
    phi_p: float,
    num_results: int,
    burnin: int,
    thin: int,
    seed: int,
    tau2: float = 0.1,
    rho: float = 0.0,
    positive_likelihood: str = "lognormal",
) -> tuple[dict[str, float], dict[str, np.ndarray], object]:
    """Fit one M-factor model and return metrics, predictions and draws."""
    config = ZINCPINGConfig(
        num_ping_factors=fitted_factors, epsilon=epsilon,
        positive_likelihood=positive_likelihood, lognormal_tau2=tau2,
        cross_correlation=rho,
    )
    occurrence_kernel = gpflow.kernels.Matern12(variance=1.0, lengthscales=phi_o)
    prevalence_kernel = gpflow.kernels.Matern12(variance=1.0, lengthscales=phi_p)
    model = ZINCPINGModel(
        locations[train_index], response[train_index], X[train_index], X[train_index],
        config, occurrence_kernel, prevalence_kernel,
    )
    sampler = ZINCPINGSampler(model, seed=seed, update_lengthscales=False)
    started = perf_counter()
    result = sampler.sample(num_results=num_results, burnin=burnin, thin=thin)
    elapsed = perf_counter() - started
    prediction = predict_held_out(
        result,
        locations[train_index],
        locations[test_index],
        X[test_index],
        occurrence_kernel,
        prevalence_kernel,
        config,
        predictive_samples=16,
        seed=seed + 91,
    )
    metrics = evaluate_predictions(
        response[test_index],
        prediction["marginal_mean"],
        prediction["occurrence_probability"],
        prediction["prevalence_mean"],
    )
    metrics["Seconds"] = elapsed
    return metrics, prediction, result


def run_repeated_benchmark(
    scenarios: list[SimulationScenario],
    repetitions: int = 3,
    fitted_factors: tuple[int, ...] = (1, 3),
    n_total: int = 1400,
    n_train: int = 1000,
    train_fraction: float | None = None,
    num_results: int = 80,
    burnin: int = 80,
    thin: int = 1,
    seed: int = 2026,
    include_classical_baselines: bool = True,
    baseline_maxiter: int = 100,
    keep_fitted: str = "all",
    checkpoint_path: str | None = None,
):
    """Run a fair repeated comparison and return tidy result tables.

    Every method receives the same Lee--Haran hurdle-lognormal sample and the
    same random 1000/400 split in the paper-scale setting.
    """
    import pandas as pd

    if repetitions < 1 or not fitted_factors:
        raise ValueError("repetitions and fitted_factors must be positive")
    if keep_fitted not in {"all", "first", "none"}:
        raise ValueError("keep_fitted must be all, first, or none")
    metric_rows: list[dict[str, float | int | str]] = []
    prediction_rows: list[dict[str, object]] = []
    for scenario_index, scenario in enumerate(scenarios):
        for repetition in range(repetitions):
            print(
                f"[{scenario_index + 1}/{len(scenarios)}] {scenario.name}; "
                f"repetition {repetition + 1}/{repetitions}", flush=True
            )
            data_seed = seed + 10_000 * scenario_index + repetition
            scenario_n = scenario.sample_size or n_total
            if scenario.data_family == "lee_haran_lognormal":
                locations, X, response, truth = make_lee_haran_semicontinuous(
                    n_total=scenario_n, rho=scenario.rho,
                    phi_o=scenario.phi_o, phi_p=scenario.phi_p,
                    tau2=scenario.tau2, zero_rate=scenario.zero_rate,
                    seed=data_seed,
                )
                fitted_likelihood = "lognormal"
                fitted_rho = scenario.rho
            elif scenario.data_family == "hurdle_gamma_ping":
                locations, X, response, truth = make_ping_simulation(
                    n=scenario_n, num_ping_factors=scenario.true_factors,
                    phi_o=scenario.phi_o, phi_p=scenario.phi_p,
                    epsilon=scenario.epsilon, sigma2_p=scenario.sigma2_p,
                    alpha=scenario.gamma_alpha, zero_rate=scenario.zero_rate,
                    seed=data_seed,
                )
                fitted_likelihood = "gamma"
                fitted_rho = 0.0
            else:
                raise ValueError(f"unknown data_family: {scenario.data_family}")
            scenario_n_train = (
                int(round(scenario_n * train_fraction))
                if train_fraction is not None else n_train
            )
            if not 0 < scenario_n_train < scenario_n:
                raise ValueError("training size must be between zero and sample size")
            train, test = stratified_train_test_indices(
                response > 0, scenario_n - scenario_n_train, data_seed + 1
            )
            if include_classical_baselines:
                for name, metrics, prediction in fit_classical_baselines(
                    locations, response, train, test,
                    lengthscale=scenario.phi_p, maxiter=baseline_maxiter,
                ):
                    metrics.update(shape_diagnostics(
                        np.asarray(truth["prevalence_mean"])[test],
                        prediction["prevalence_mean"],
                    ))
                    metric_rows.append({
                        "Scenario": scenario.name,
                        "Repetition": repetition + 1,
                        "Model": name,
                        "Positive_Rate": float(np.mean(response > 0)),
                        **metrics,
                    })
                    if keep_fitted == "all" or (keep_fitted == "first" and repetition == 0):
                        prediction_rows.append({
                        "Scenario": scenario.name,
                        "Repetition": repetition + 1,
                        "Model": name,
                        "test_locations": locations[test],
                        "observed": response[test],
                        "true_prevalence_mean": np.asarray(truth["prevalence_mean"])[test],
                        "prediction": prediction,
                        "result": None,
                        })
            for factors in fitted_factors:
                metrics, prediction, result = fit_one_model(
                    locations, X, response, train, test, factors,
                    scenario.epsilon, scenario.phi_o, scenario.phi_p,
                    num_results, burnin, thin, data_seed + 100 * factors,
                    scenario.tau2, fitted_rho,
                    fitted_likelihood,
                )
                metrics.update(shape_diagnostics(
                    np.asarray(truth["prevalence_mean"])[test],
                    prediction["prevalence_mean"],
                ))
                metric_rows.append({
                    "Scenario": scenario.name,
                    "Repetition": repetition + 1,
                    "Model": "ZIGP" if factors == 1 else f"ZINC-PING (M={factors})",
                    "Positive_Rate": float(np.mean(response > 0)),
                    **metrics,
                })
                if keep_fitted == "all" or (keep_fitted == "first" and repetition == 0):
                    prediction_rows.append({
                    "Scenario": scenario.name,
                    "Repetition": repetition + 1,
                    "Model": "ZIGP" if factors == 1 else f"ZINC-PING (M={factors})",
                    "test_locations": locations[test],
                    "observed": response[test],
                    "true_prevalence_mean": np.asarray(truth["prevalence_mean"])[test],
                    "prediction": prediction,
                    "result": result,
                    })
            if checkpoint_path is not None:
                pd.DataFrame(metric_rows).to_csv(checkpoint_path, index=False)
    return pd.DataFrame(metric_rows), prediction_rows
