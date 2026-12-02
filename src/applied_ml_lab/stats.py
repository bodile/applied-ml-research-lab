"""Paired seed-level effects and exploratory cell averages."""

from collections import defaultdict
from statistics import mean

import numpy as np

BASE = "n4000-noise00"
SMALL = "n250-noise00"
NOISY = "n4000-noise30"
PRIMARY = {
    "sample_gain_difference": [
        ("boosting", BASE, 0.0, 1),
        ("boosting", SMALL, 0.0, -1),
        ("logistic", BASE, 0.0, -1),
        ("logistic", SMALL, 0.0, 1),
    ],
    "noise_loss_difference": [
        ("boosting", BASE, 0.0, 1),
        ("boosting", NOISY, 0.0, -1),
        ("logistic", BASE, 0.0, -1),
        ("logistic", NOISY, 0.0, 1),
    ],
    "boosting_shift_loss": [
        ("boosting", BASE, 0.0, 1),
        ("boosting", BASE, 2.0, -1),
    ],
}
MEASURES = (
    "auroc",
    "brier",
    "all_error",
    "lower_error",
    "upper_error",
    "all_prevalence",
    "lower_prevalence",
    "upper_prevalence",
    "all_n",
    "lower_n",
    "upper_n",
)


def paired_effects(evaluations, config):
    lookup = {
        (row["seed"], row["model"], row["condition"], row["shift"]): row["auroc"]
        for row in evaluations
        if row["generator"] == "nonlinear" and row["status"] == "ok"
    }
    settings = config["bootstrap"]
    results = []
    for index, (contrast, terms) in enumerate(PRIMARY.items()):
        complete = []
        missing = []
        for seed in config["study_seeds"]:
            try:
                value = sum(
                    sign * lookup[(seed, model, condition, shift)]
                    for model, condition, shift, sign in terms
                )
            except KeyError:
                missing.append(seed)
            else:
                complete.append({"contrast": contrast, "seed": seed, "effect": value})
        scores = np.array([row["effect"] for row in complete])
        n = len(scores)
        low, high = None, None
        if n >= settings["minimum_pairs"]:
            rng = np.random.Generator(
                np.random.PCG64(np.random.SeedSequence([settings["seed"], index]))
            )
            indices = rng.integers(0, n, size=(settings["draws"], n))
            alpha = (1 - settings["confidence"]) / 2
            bounds = np.quantile(scores[indices].mean(axis=1), [alpha, 1 - alpha])
            low, high = (float(bound) for bound in bounds)
        results.append(
            {
                "contrast": contrast,
                "estimate": float(scores.mean()) if n else None,
                "ci_low": low,
                "ci_high": high,
                "complete_pairs": n,
                "planned_pairs": len(config["study_seeds"]),
                "missing_seeds": missing,
                "interval_status": "estimated" if low is not None else "insufficient_pairs",
                "seed_effects": complete,
            }
        )
    return results


def cell_averages(evaluations):
    fields = ("generator", "model", "condition", "n", "noise", "shift")
    grouped = defaultdict(list)
    for row in evaluations:
        grouped[tuple(row[field] for field in fields)].append(row)
    result = []
    for key, rows in sorted(grouped.items()):
        ok = [row for row in rows if row["status"] == "ok"]
        cell = {
            **dict(zip(fields, key, strict=True)),
            "seeds_ok": len(ok),
            "seeds_planned": len(rows),
        }
        for measure in MEASURES:
            values = [row[measure] for row in ok if row[measure] is not None]
            cell[measure] = mean(values) if values else None
            if measure.endswith("_error"):
                cell[f"{measure}_seeds"] = len(values)
        result.append(cell)
    return result
