"""Budgeted work and clean-pilot selection."""

import signal
import warnings
from collections import defaultdict
from contextlib import contextmanager
from statistics import median
from time import perf_counter

from sklearn.exceptions import ConvergenceWarning

from .metrics import probability_metrics
from .models import build_model, predict


class DeadlineExceeded(TimeoutError):
    pass


@contextmanager
def before_deadline(deadline):
    remaining = deadline - perf_counter()
    if remaining <= 0:
        raise DeadlineExceeded("Wall budget exhausted")

    def expired(signum, frame):
        raise DeadlineExceeded("Wall budget exhausted during work")

    previous_handler = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def fit_model(model, params, fit_seed, train):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return build_model(model, params, fit_seed).fit(train.x, train.y)


def pilot_work(world, train, task, deadline):
    start = perf_counter()
    with before_deadline(deadline):
        model = fit_model(task["model"], task["parameters"], task["fit_seed"], train)
        fit_seconds = perf_counter() - start
        validation = world.validation
        metrics = probability_metrics(validation.y, predict(model, validation.x))
    return {
        "fit_seconds": fit_seconds,
        "score_seconds": perf_counter() - start - fit_seconds,
        **metrics,
    }


def freeze_models(pilot_rows, config):
    grouped = defaultdict(list)
    for row in pilot_rows:
        grouped[(row["generator"], row["model"], row["candidate"])].append(row)
    choices = {}
    seeds = config["pilot_seeds"]
    for generator in config["generators"]:
        choices[generator] = {}
        for model, spec in sorted(config["models"].items()):
            candidates = [grouped[(generator, model, i)] for i in range(len(spec["grid"]))]
            if any(
                {row["seed"] for row in rows if row["status"] == "ok"} != set(seeds)
                for rows in candidates
            ):
                continue
            winner = max(
                range(len(candidates)),
                key=lambda i: sum(row["auroc"] for row in candidates[i]) / len(seeds),
            )
            rows = candidates[winner]
            choices[generator][model] = {
                "candidate": winner,
                "parameters": rows[0]["parameters"],
                "mean_validation_auroc": sum(row["auroc"] for row in rows) / len(seeds),
            }
    return choices


def estimate_runtime(pilot_rows, choices, plan, config):
    estimates = []
    for generator, models in choices.items():
        for model, selection in models.items():
            timings = [
                row
                for row in pilot_rows
                if row["generator"] == generator
                and row["model"] == model
                and row["candidate"] == selection["candidate"]
            ]
            fits = sum(
                row["generator"] == generator and row["model"] == model for row in plan["fits"]
            )
            evaluations = sum(
                row["generator"] == generator and row["model"] == model
                for row in plan["evaluations"]
            )
            fit_seconds = median(row["fit_seconds"] for row in timings)
            score_seconds = median(row["score_seconds"] for row in timings)
            estimated_seconds = (
                fits * fit_seconds
                + evaluations * score_seconds * config["test_size"] / config["validation_size"]
            )
            estimates.append(
                {
                    "generator": generator,
                    "model": model,
                    "fits": fits,
                    "evaluations": evaluations,
                    "estimated_seconds": estimated_seconds,
                }
            )
    full_coverage = sum(row["fits"] for row in estimates) == len(plan["fits"])
    return {
        "groups": estimates,
        "estimated_work_seconds": (
            sum(row["estimated_seconds"] for row in estimates) if full_coverage else None
        ),
        "all_groups_covered": full_coverage,
    }
