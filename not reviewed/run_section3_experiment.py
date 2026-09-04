"""Run the fitted ZINC analyses for the manuscript's Section 3 protocol.

The default configuration is deliberately small and is meant to verify the whole
data-generation -> fit -> held-out-scoring path in the existing ``zinc-ping``
Conda environment.  Use ``--paper-scale`` only for the 1000/400 design in the
paper, and increase ``--repetitions`` to 100 for a publication run.

This runner reports only models that are actually implemented locally: ordinary
GPR and ZINC with PING orders 1, 3, and 5.  It never labels a local surrogate as
ZIGP or PICAR-Z.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter

import gpflow
import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(WORK))

from section3_protocol import evaluate_predictions, simulation_i, simulation_ii
from zinc_ping.model import ZINCPINGConfig, ZINCPINGModel
from zinc_ping.prediction import predict_held_out
from zinc_ping.sampler import ZINCPINGSampler


def _gpr_mean(train_locations: np.ndarray, train_response: np.ndarray,
              test_locations: np.ndarray, maxiter: int) -> np.ndarray:
    """Fit the paper's one-part GPR comparator and return E(Z | training data)."""
    kernel = gpflow.kernels.Matern12(variance=1.0, lengthscales=0.2)
    model = gpflow.models.GPR(
        data=(train_locations, train_response[:, None]), kernel=kernel,
        mean_function=gpflow.mean_functions.Constant(float(train_response.mean())),
    )
    gpflow.optimizers.Scipy().minimize(
        model.training_loss, model.trainable_variables,
        options={"maxiter": maxiter}, compile=False,
    )
    mean, _ = model.predict_f(test_locations)
    return np.maximum(mean.numpy().reshape(-1), 0.0)


def _fit_zinc(data, order: int, draws: int, burnin: int, seed: int):
    """Fit the proposed Gamma ZINC model, including its intentionally misspecified use in Simulation II."""
    config = ZINCPINGConfig(
        num_ping_factors=order, epsilon=0.05, near_zero_cutoff=0.15,
        positive_likelihood="gamma",
    )
    occurrence_kernel = gpflow.kernels.Matern12(variance=1.0, lengthscales=0.2)
    prevalence_kernel = gpflow.kernels.Matern12(variance=1.0, lengthscales=0.2)
    model = ZINCPINGModel(
        data.train_locations, data.train_response, data.train_X, data.train_X,
        config, occurrence_kernel, prevalence_kernel,
    )
    started = perf_counter()
    result = ZINCPINGSampler(model, seed=seed, update_lengthscales=False).sample(
        num_results=draws, burnin=burnin
    )
    prediction = predict_held_out(
        result, data.train_locations, data.test_locations, data.test_X,
        occurrence_kernel, prevalence_kernel, config, predictive_samples=0, seed=seed + 1,
    )
    metrics = evaluate_predictions(
        data.test_response, prediction["occurrence_probability"],
        prediction["prevalence_mean"], prediction["marginal_mean"],
        prediction["near_zero_probability"],
    )
    truth = data.truth
    metrics["RMSEpi"] = float(np.sqrt(np.mean((prediction["occurrence_probability"] - truth["pi"]) ** 2)))
    metrics["RMSEm"] = float(np.sqrt(np.mean((prediction["prevalence_mean"] - truth["prevalence_mean"]) ** 2)))
    metrics["RMSEq"] = float(np.sqrt(np.mean((prediction["near_zero_probability"] - truth["near_zero_probability"]) ** 2)))
    metrics["Seconds"] = perf_counter() - started
    return metrics


def _gpr_metrics(data, maxiter: int):
    mean = _gpr_mean(data.train_locations, data.train_response, data.test_locations, maxiter)
    # GPR has no occurrence, positive-prevalence or near-zero probability estimands.
    return {
        "RMSEall": float(np.sqrt(np.mean((data.test_response - mean) ** 2))),
        "MAEall": float(np.mean(np.abs(data.test_response - mean))),
    }


def _row(scenario: str, repetition: int, model: str, metrics: dict[str, float], truth: dict):
    return {
        "Scenario": scenario, "Repetition": repetition, "Model": model,
        "RealizedZeroRate": truth["realized_zero_rate"], **metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-scale", action="store_true", help="use n_train=1000 and n_test=400")
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--draws", type=int, default=8, help="retained MCMC draws per fit")
    parser.add_argument("--burnin", type=int, default=8, help="MCMC burn-in iterations per fit")
    parser.add_argument("--gpr-maxiter", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20260903)
    args = parser.parse_args()
    if args.repetitions < 1 or args.draws < 1 or args.burnin < 0:
        parser.error("repetitions/draws must be positive and burnin must be nonnegative")

    n_train, n_test = (1000, 400) if args.paper_scale else (32, 16)
    rows = []
    scenarios = [("sim1", 0.30, 1), ("sim1", 0.30, 3), ("sim1", 0.70, 1), ("sim1", 0.70, 3),
                 ("sim2", 0.0), ("sim2", 0.7)]
    for repetition in range(1, args.repetitions + 1):
        for index, setting in enumerate(scenarios):
            seed = args.seed + 1000 * repetition + index
            if setting[0] == "sim1":
                _, zero_rate, true_order = setting
                data = simulation_i(zero_rate, true_order, seed, n_train, n_test)
            else:
                _, rho = setting
                data = simulation_ii(rho, seed, n_train, n_test)
            print(f"{data.name}: repetition {repetition}/{args.repetitions}", flush=True)
            rows.append(_row(data.name, repetition, "GPR", _gpr_metrics(data, args.gpr_maxiter), data.truth))
            for order in (1, 3, 5):
                metrics = _fit_zinc(data, order, args.draws, args.burnin, seed + order)
                rows.append(_row(data.name, repetition, f"ZINC-{order}", metrics, data.truth))

    output = HERE / "results"
    output.mkdir(exist_ok=True)
    destination = output / "section3_fitted_metrics.csv"
    columns = sorted({column for row in rows for column in row})
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {destination}")


if __name__ == "__main__":
    main()
