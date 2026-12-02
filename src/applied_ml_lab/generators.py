"""Original fictional tabular data-generating processes."""

import numpy as np

FEATURES = tuple(f"x{i}" for i in range(8))
SCHEMA = {
    "features": FEATURES,
    "feature_dtype": "float64",
    "label_dtype": "uint8",
    "positive_class": 1,
    "shift_feature": FEATURES[0],
}
GENERATOR_IDS = {"linear": 1, "nonlinear": 2}


def probabilities(generator, x):
    if generator == "linear":
        logit = 1.2 * x[:, 0] - 0.9 * x[:, 1] + 0.7 * x[:, 2] - 0.5 * x[:, 3] + 0.25 * x[:, 4]
    elif generator == "nonlinear":
        logit = (
            2.2 * x[:, 0] * x[:, 1]
            - 1.6 * x[:, 2] * x[:, 3]
            + 0.65 * x[:, 0]
            - 0.45 * x[:, 4]
            + 0.35 * x[:, 5]
        )
    else:
        raise ValueError(f"Unknown generator {generator}")
    return 1.0 / (1.0 + np.exp(-logit))


def clean_labels(generator, x, uniform):
    return (uniform < probabilities(generator, x)).astype(np.uint8)


def latent_rows(rng, n):
    return rng.standard_normal((n, len(FEATURES))), rng.random(n)
