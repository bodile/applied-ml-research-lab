"""Discrimination, probability error and test-domain threshold errors."""

import numpy as np
from sklearn.metrics import roc_auc_score


def probability_metrics(y, probability):
    if probability.shape != y.shape or not np.isfinite(probability).all():
        raise ValueError("Invalid prediction shape or non-finite probability")
    if ((probability < 0) | (probability > 1)).any():
        raise ValueError("Probabilities must lie between zero and one")
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("AUROC requires both classes")
    return {
        "auroc": float(roc_auc_score(y, probability)),
        "brier": float(np.mean((probability - y) ** 2)),
    }


def evaluate(split, probability, deciles):
    y = split.y
    values = probability_metrics(y, probability)
    misclassified = (probability >= 0.5) != y
    lower, upper = deciles
    feature = split.x[:, 0]
    strata = {
        "all": np.ones(len(y), dtype=bool),
        "lower": feature < lower,
        "upper": feature > upper,
    }
    for name, mask in strata.items():
        count = int(mask.sum())
        values[f"{name}_n"] = count
        values[f"{name}_error"] = float(misclassified[mask].mean()) if count else None
        values[f"{name}_prevalence"] = float(y[mask].mean()) if count else None
    return values
