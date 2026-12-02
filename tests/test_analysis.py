import numpy as np
import pytest

from applied_ml_lab.metrics import evaluate, probability_metrics
from applied_ml_lab.splits import Split
from applied_ml_lab.stats import PRIMARY, paired_effects


def test_metrics_ties_and_tails():
    y = np.array([0, 1, 0, 1])
    prob = np.array([0.1, 0.5, 0.5, 0.9])
    x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    split = Split(np.arange(len(y)), x, y)
    result = evaluate(split, prob, (-1.0, 0.5))
    assert result["auroc"] == pytest.approx(0.875)
    assert result["brier"] == pytest.approx(0.13)
    assert result["all_error"] == 0.25
    assert result["lower_n"] == 1 and result["lower_error"] == 0
    assert result["upper_n"] == 2 and result["upper_error"] == 0.5
    assert evaluate(split, prob, (-3.0, 0.5))["lower_error"] is None
    with pytest.raises(ValueError, match="both classes"):
        probability_metrics(np.zeros(4), prob)
    with pytest.raises(ValueError, match="non-finite"):
        probability_metrics(y, np.full(4, np.nan))


def test_seed_block_bootstrap_and_incomplete_pairs(smoke):
    smoke["study_seeds"] = list(range(20))
    keys = {(m, c, d) for terms in PRIMARY.values() for m, c, d, _ in terms}
    rows = []
    for seed in smoke["study_seeds"]:
        for model, condition, shift in sorted(keys):
            # A common driver is shared by all cells and cancels inside each seed.
            score = 0.55 + seed / 200
            if (model, condition, shift) == ("boosting", "n4000-noise00", 0):
                score += 0.06 + seed / 500
            rows.append(
                {
                    "model": model,
                    "condition": condition,
                    "shift": shift,
                    "seed": seed,
                    "generator": "nonlinear",
                    "auroc": score,
                    "status": "ok",
                }
            )
    estimates = paired_effects(rows, smoke)
    assert estimates == paired_effects(rows[::-1], smoke)
    for index, result in enumerate(estimates):
        effects = np.array([0.06 + seed / 500 for seed in range(20)])
        rng = np.random.default_rng(np.random.SeedSequence([smoke["bootstrap"]["seed"], index]))
        expected = np.quantile(rng.choice(effects, size=(10000, 20)).mean(axis=1), [0.025, 0.975])
        assert result["complete_pairs"] == 20
        assert result["estimate"] == pytest.approx(0.079)
        assert [result["ci_low"], result["ci_high"]] == pytest.approx(expected)
    next(row for row in rows if row["shift"] == 2.0)["status"] = "failed"
    size, noise, shift = paired_effects(rows, smoke)
    assert (size["complete_pairs"], noise["complete_pairs"], shift["complete_pairs"]) == (
        20,
        20,
        19,
    )
    assert shift["ci_low"] is None and shift["missing_seeds"] == [0]
