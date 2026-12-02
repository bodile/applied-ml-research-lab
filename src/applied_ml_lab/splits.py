"""Independent seeded streams and coupled source/target test domains."""

from dataclasses import dataclass

import numpy as np

from .generators import GENERATOR_IDS, clean_labels, latent_rows

# Permanent stream IDs. Derivation is independent of loop order.
STREAMS = {
    "train": 1,
    "validation": 2,
    "test": 3,
    "flips": 4,
    "logistic": 11,
    "boosting": 12,
    "mlp": 13,
}


def seed_sequence(seed, generator, stream):
    return np.random.SeedSequence([seed, GENERATOR_IDS[generator], STREAMS[stream]])


def model_seed(seed, generator, model):
    return int(seed_sequence(seed, generator, model).generate_state(1)[0])


def rng_for(seed, generator, stream):
    return np.random.Generator(np.random.PCG64(seed_sequence(seed, generator, stream)))


@dataclass(frozen=True)
class Split:
    ids: np.ndarray
    x: np.ndarray
    y: np.ndarray


@dataclass(frozen=True)
class World:
    train: Split
    validation: Split
    tests: dict[float, Split]
    flip_uniform: np.ndarray


def make_world(seed, generator, config):
    n = max(config["train_sizes"])
    nv, nt = config["validation_size"], config["test_size"]
    train_x, train_u = latent_rows(rng_for(seed, generator, "train"), n)
    val_x, val_u = latent_rows(rng_for(seed, generator, "validation"), nv)
    test_x, test_u = latent_rows(rng_for(seed, generator, "test"), nt)
    train = Split(np.arange(n), train_x, clean_labels(generator, train_x, train_u))
    validation = Split(np.arange(n, n + nv), val_x, clean_labels(generator, val_x, val_u))
    ids = np.arange(n + nv, n + nv + nt)
    tests = {}
    for shift in config["shift_means"]:
        x = test_x.copy()
        x[:, 0] += shift
        tests[shift] = Split(ids, x, clean_labels(generator, x, test_u))
    flips = rng_for(seed, generator, "flips").random(n)
    return World(train, validation, tests, flips)
