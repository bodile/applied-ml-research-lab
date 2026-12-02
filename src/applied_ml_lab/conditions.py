"""Treatment matrix and per-world audit rows."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from .records import arrays_digest, digest
from .splits import Split, model_seed


@dataclass(frozen=True)
class Condition:
    n: int
    noise: float

    @property
    def key(self):
        return f"n{self.n}-noise{round(100 * self.noise):02d}"

    @property
    def baseline(self):
        return self.n == 4000 and self.noise == 0.0


def conditions(config):
    return [
        *(Condition(n, 0.0) for n in config["train_sizes"]),
        *(Condition(max(config["train_sizes"]), rate) for rate in config["noise_rates"][1:]),
    ]


def training_input(world, condition):
    n = condition.n
    clean = world.train.y[:n]
    mask = world.flip_uniform[:n] < condition.noise
    return Split(world.train.ids[:n], world.train.x[:n], clean ^ mask), mask


def shift_levels(config, condition):
    return config["shift_means"] if condition.baseline else [0.0]


def thresholds(world):
    lower, upper = np.quantile(world.train.x[:, 0], [0.1, 0.9])
    return float(lower), float(upper)


def split_record(split):
    return {
        "n": len(split.ids),
        "rows_sha256": arrays_digest(split.ids),
        "split_sha256": arrays_digest(split.ids, split.x, split.y),
        "prevalence": float(split.y.mean()),
        "feature_mean": float(split.x[:, 0].mean()),
    }


def audit_world(seed, generator, world, config, phase):
    train = {}
    schedule = conditions(config) if phase == "study" else [Condition(4000, 0.0)]
    for condition in schedule:
        split, mask = training_input(world, condition)
        train[condition.key] = {
            **split_record(split),
            "mask_sha256": arrays_digest(mask),
            "clean_prevalence": float(world.train.y[: condition.n].mean()),
            "requested_flip_rate": condition.noise,
            "realised_flip_rate": float(mask.mean()),
            "flipped": int(mask.sum()),
        }
    record = {
        "phase": phase,
        "seed": seed,
        "generator": generator,
        "training": train,
        "clean_pool": split_record(world.train),
        "validation": split_record(world.validation),
        "source_deciles": list(thresholds(world)),
        "tests": (
            [{"shift": shift, **split_record(split)} for shift, split in world.tests.items()]
            if phase == "study"
            else []
        ),
    }
    return {**record, "world_sha256": digest(record)}


def blocks(config, phase):
    return product(config[f"{phase}_seeds"], config["generators"])


def plan_run(config):
    schedule = conditions(config)
    pilots = []
    fits = []
    evaluations = []
    for seed, generator in blocks(config, "pilot"):
        for name, spec in sorted(config["models"].items()):
            for index, parameters in enumerate(spec["grid"]):
                pilots.append(
                    {
                        "id": f"pilot-{seed}-{generator}-{name}-{index}",
                        "seed": seed,
                        "generator": generator,
                        "model": name,
                        "candidate": index,
                        "fit_seed": model_seed(seed, generator, name),
                        "parameters": {**spec["fixed"], **parameters},
                    }
                )
    for seed, generator in blocks(config, "study"):
        for condition, model in product(schedule, sorted(config["models"])):
            ident = f"{seed}-{generator}-{condition.key}-{model}"
            task = {
                "id": ident,
                "seed": seed,
                "generator": generator,
                "model": model,
                "condition": condition.key,
                "n": condition.n,
                "noise": condition.noise,
                "fit_seed": model_seed(seed, generator, model),
            }
            fits.append(task)
            for shift in shift_levels(config, condition):
                evaluations.append(
                    {
                        **task,
                        "id": f"{ident}-shift{shift:g}",
                        "fit_id": ident,
                        "shift": shift,
                    }
                )
    return {"pilot": pilots, "fits": fits, "evaluations": evaluations}
