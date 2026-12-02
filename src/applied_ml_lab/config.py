"""Load the versioned profiles and check their scientific design."""

from pathlib import Path

import yaml


def load_config(path):
    path = Path(path)
    config = yaml.safe_load(path.read_text())
    if base := config.pop("extends", None):
        config = {**load_config(path.with_name(base)), **config}
    validate(config)
    return config


def validate(config):
    if config["profile"] not in {"study", "smoke"}:
        raise ValueError("Unknown profile")
    if config["generators"] != ["linear", "nonlinear"]:
        raise ValueError("Expected the two declared generators")
    if (
        config["train_sizes"] != [250, 1000, 4000]
        or config["noise_rates"] != [0.0, 0.1, 0.2, 0.3]
        or config["shift_means"] != [0.0, 1.0, 2.0]
    ):
        raise ValueError("Treatment levels must match the protocol")
    seeds = config["pilot_seeds"] + config["study_seeds"]
    if (
        len(config["pilot_seeds"]) < 2
        or not config["study_seeds"]
        or len(set(seeds)) != len(seeds)
        or any(type(seed) is not int or seed < 0 for seed in seeds)
    ):
        raise ValueError("Provide unique non-negative pilot and study seeds")
    if config["profile"] == "study" and len(config["study_seeds"]) != 20:
        raise ValueError("The study profile requires 20 seeds")
    if set(config["models"]) != {"logistic", "boosting", "mlp"} or any(
        len(spec["grid"]) != 3 for spec in config["models"].values()
    ):
        raise ValueError("Use three candidates for each declared model")
    if config["validation_size"] < 2 or config["test_size"] < 2:
        raise ValueError("Evaluation splits require at least two rows")
    compute = config["compute"]
    if compute["threads"] != 1 or any(
        compute[key] <= 0 for key in ("max_seconds", "max_pilot_fits", "max_study_fits")
    ):
        raise ValueError("Use positive limits and one numerical thread")
    boot = config["bootstrap"]
    if boot["minimum_pairs"] < 20 or boot["draws"] < 1000 or boot["confidence"] != 0.95:
        raise ValueError("Invalid bootstrap design")
    if not 0 < config["repeat_absolute_tolerance"] < 1:
        raise ValueError("Invalid repeat tolerance")
