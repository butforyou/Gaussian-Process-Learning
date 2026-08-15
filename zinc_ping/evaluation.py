"""Validation metrics for semi-continuous spatial predictions."""

from __future__ import annotations

import numpy as np


def _binary_auc(truth: np.ndarray, score: np.ndarray) -> float:
    """AUC via pairwise concordance; ties receive half credit."""
    positive = score[truth == 1]
    negative = score[truth == 0]
    if len(positive) == 0 or len(negative) == 0:
        return float("nan")
    comparisons = positive[:, None] - negative[None, :]
    return float(np.mean(comparisons > 0) + 0.5 * np.mean(comparisons == 0))


def stratified_train_test_indices(
    labels: np.ndarray, n_test: int, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Dependency-free approximately stratified random split."""
    labels = np.asarray(labels).astype(int)
    if not 0 < n_test < len(labels):
        raise ValueError("n_test must be between zero and sample size")
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(labels == value) for value in np.unique(labels)]
    test_parts = []
    remaining = n_test
    for group_index, group in enumerate(groups):
        shuffled = rng.permutation(group)
        if group_index == len(groups) - 1:
            count = remaining
        else:
            count = int(round(n_test * len(group) / len(labels)))
            count = min(count, remaining)
        test_parts.append(shuffled[:count])
        remaining -= count
    test = np.sort(np.concatenate(test_parts))
    train = np.setdiff1d(np.arange(len(labels)), test)
    return train, test


def evaluate_predictions(
    observed: np.ndarray,
    predicted_mean: np.ndarray,
    occurrence_probability: np.ndarray,
    prevalence_mean: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute regression and zero/non-zero classification metrics."""
    observed = np.asarray(observed).reshape(-1)
    truth = (observed > 0).astype(int)
    predicted_class = (np.asarray(occurrence_probability) >= threshold).astype(int)
    positive = truth.astype(bool)
    tp = int(np.sum((truth == 1) & (predicted_class == 1)))
    fp = int(np.sum((truth == 0) & (predicted_class == 1)))
    fn = int(np.sum((truth == 1) & (predicted_class == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    metrics = {
        "RMSE": float(np.sqrt(np.mean((observed - predicted_mean) ** 2))),
        "MAE": float(np.mean(np.abs(observed - predicted_mean))),
        "F1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "Accuracy": float(np.mean(truth == predicted_class)),
        "Precision": float(precision),
        "Recall": float(recall),
        "AUC": _binary_auc(truth, np.asarray(occurrence_probability)),
    }
    metrics["Positive_RMSE"] = (
        float(np.sqrt(np.mean((observed[positive] - prevalence_mean[positive]) ** 2)))
        if np.any(positive)
        else float("nan")
    )
    return metrics
