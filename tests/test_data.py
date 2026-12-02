import numpy as np
import pytest

from applied_ml_lab.conditions import Condition, audit_world, training_input
from applied_ml_lab.generators import clean_labels, latent_rows, probabilities
from applied_ml_lab.splits import make_world, model_seed, rng_for, seed_sequence


@pytest.mark.parametrize("generator", ["linear", "nonlinear"])
def test_split_independence_and_seed_wiring(smoke, generator):
    world = make_world(2001, generator, smoke)
    independent = (world.train, world.validation, world.tests[0.0])
    assert len(set(np.concatenate([s.ids for s in independent]))) == sum(
        len(s.ids) for s in independent
    )
    streams = ["train", "validation", "test", "flips", "logistic", "boosting", "mlp"]
    states = {tuple(seed_sequence(2001, generator, s).generate_state(4)) for s in streams}
    assert len(states) == len(streams)
    for stream, split in zip(streams[:3], independent, strict=True):
        x, u = latent_rows(rng_for(2001, generator, stream), len(split.ids))
        np.testing.assert_array_equal(x, split.x)
        np.testing.assert_array_equal(clean_labels(generator, x, u), split.y)
    assert not np.array_equal(world.train.x[:50], world.validation.x[:50])
    assert not np.array_equal(world.validation.x[:50], world.tests[0.0].x[:50])
    assert model_seed(2001, generator, "mlp") != model_seed(2002, generator, "mlp")
    repeat = make_world(2001, generator, smoke)
    assert audit_world(2001, generator, world, smoke, "study") == audit_world(
        2001, generator, repeat, smoke, "study"
    )


def test_prefixes_and_symmetric_nested_masks(smoke):
    world = make_world(2001, "nonlinear", smoke)
    small, _ = training_input(world, Condition(250, 0.0))
    mid, _ = training_input(world, Condition(1000, 0.0))
    full, _ = training_input(world, Condition(4000, 0.0))
    for small_split, big_split in ((small, mid), (mid, full)):
        n = len(small_split.ids)
        np.testing.assert_array_equal(small_split.ids, big_split.ids[:n])
        np.testing.assert_array_equal(small_split.x, big_split.x[:n])
        np.testing.assert_array_equal(small_split.y, big_split.y[:n])
    previous = np.zeros(len(full.ids), dtype=bool)
    for noise in smoke["noise_rates"]:
        noisy, mask = training_input(world, Condition(4000, noise))
        assert np.all(~previous | mask)
        np.testing.assert_array_equal(mask, world.flip_uniform < noise)
        np.testing.assert_array_equal(noisy.ids, full.ids)
        np.testing.assert_array_equal(noisy.x, full.x)
        np.testing.assert_array_equal(noisy.y, full.y ^ mask)
        previous = mask
    assert (full.y[previous] == 0).any() and (full.y[previous] == 1).any()


@pytest.mark.parametrize("generator", ["linear", "nonlinear"])
def test_shift_coupling_and_unchanged_conditional(generator, smoke):
    world = make_world(2001, generator, smoke)
    source, u = latent_rows(rng_for(2001, generator, "test"), smoke["test_size"])
    for shift, split in world.tests.items():
        np.testing.assert_array_equal(split.ids, world.tests[0.0].ids)
        np.testing.assert_array_equal(split.x[:, 1:], source[:, 1:])
        np.testing.assert_array_equal(split.x[:, 0], source[:, 0] + shift)
        np.testing.assert_array_equal(split.y, u < probabilities(generator, split.x))
    assert np.count_nonzero(world.tests[0.0].y != world.tests[2.0].y) > 0
