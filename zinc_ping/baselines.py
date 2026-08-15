"""Classical GP baselines used in the ZINC--PING comparison table."""

from __future__ import annotations

from time import perf_counter

import gpflow
import numpy as np
import tensorflow as tf

from .evaluation import evaluate_predictions


def _fit_gpr(x_train, y_train, x_test, lengthscale, maxiter):
    kernel = gpflow.kernels.Matern12(variance=1.0, lengthscales=lengthscale)
    model = gpflow.models.GPR(
        data=(np.asarray(x_train, np.float64), np.asarray(y_train, np.float64)[:, None]),
        kernel=kernel,
        mean_function=gpflow.mean_functions.Constant(float(np.mean(y_train))),
    )
    gpflow.optimizers.Scipy().minimize(
        model.training_loss, model.trainable_variables,
        options={"maxiter": maxiter}, compile=False,
    )
    mean, _ = model.predict_f(np.asarray(x_test, np.float64))
    return mean.numpy().reshape(-1)


def _fit_gpc(x_train, labels, x_test, lengthscale, maxiter):
    kernel = gpflow.kernels.Matern12(variance=1.0, lengthscales=lengthscale)
    model = gpflow.models.VGP(
        data=(np.asarray(x_train, np.float64), np.asarray(labels, np.float64)[:, None]),
        kernel=kernel, likelihood=gpflow.likelihoods.Bernoulli(),
    )
    gpflow.optimizers.Scipy().minimize(
        model.training_loss, model.trainable_variables,
        options={"maxiter": maxiter}, compile=False,
    )
    probability, _ = model.predict_y(np.asarray(x_test, np.float64))
    return probability.numpy().reshape(-1)


def fit_classical_baselines(
    locations: np.ndarray,
    response: np.ndarray,
    train_index: np.ndarray,
    test_index: np.ndarray,
    lengthscale: float = 0.2,
    maxiter: int = 100,
) -> list[tuple[str, dict[str, float], dict[str, np.ndarray]]]:
    """Fit ZERO, GPC, GPR, GPCR and GPCR-positive on one shared split."""
    tf.random.set_seed(0)
    x_train, x_test = locations[train_index], locations[test_index]
    y_train, y_test = response[train_index], response[test_index]
    labels = (y_train > 0).astype(float)
    started = perf_counter()
    probability = _fit_gpc(x_train, labels, x_test, lengthscale, maxiter)
    gpr_all = np.maximum(_fit_gpr(x_train, y_train, x_test, lengthscale, maxiter), 0.0)
    positive = y_train > 0
    if np.sum(positive) < 2:
        gpr_positive = np.full(len(test_index), np.mean(y_train[positive]) if np.any(positive) else 0.0)
    else:
        gpr_positive = np.maximum(
            _fit_gpr(x_train[positive], y_train[positive], x_test, lengthscale, maxiter), 0.0
        )
    elapsed = perf_counter() - started
    prevalence_scale = float(np.mean(y_train[positive])) if np.any(positive) else 0.0
    specifications = {
        "ZERO": (np.zeros_like(y_test), np.zeros_like(y_test), np.zeros_like(y_test)),
        "GPC": (probability * prevalence_scale, probability, np.full_like(y_test, prevalence_scale)),
        "GPR": (gpr_all, (gpr_all > 0).astype(float), gpr_all),
        "GPCR": (probability * gpr_all, probability, gpr_all),
        "GPCR≠0": (probability * gpr_positive, probability, gpr_positive),
    }
    output = []
    for name, (predicted, occurrence_probability, prevalence_mean) in specifications.items():
        metrics = evaluate_predictions(
            y_test, predicted, occurrence_probability, prevalence_mean
        )
        metrics["Seconds"] = 0.0 if name == "ZERO" else elapsed
        output.append((name, metrics, {
            "marginal_mean": predicted,
            "occurrence_probability": occurrence_probability,
            "prevalence_mean": prevalence_mean,
        }))
    return output
