from pathlib import Path

import numpy as np
import pytest
import torch

from applied_ml_lab import runner
from applied_ml_lab.conditions import plan_run
from applied_ml_lab.config import load_config
from applied_ml_lab.models import build_model
from applied_ml_lab.records import read_json, read_rows, run_directory
from applied_ml_lab.reporting import collect, coverage
from applied_ml_lab.train import freeze_models

ROOT = Path(__file__).resolve().parents[1]


def test_study_plan():
    config = load_config(ROOT / "configs" / "study.yaml")
    plan = plan_run(config)
    assert [len(plan[part]) for part in ("pilot", "fits", "evaluations")] == [36, 720, 960]
    assert not {r["seed"] for r in plan["pilot"]} & {r["seed"] for r in plan["fits"]}
    assert len({r["id"] for r in plan["evaluations"]}) == 960
    for fit in plan["fits"]:
        shifts = [r["shift"] for r in plan["evaluations"] if r["fit_id"] == fit["id"]]
        assert shifts == ([0.0, 1.0, 2.0] if fit["condition"] == "n4000-noise00" else [0.0])


def test_pilot_ties_and_missing_candidates(smoke):
    plan = plan_run(smoke)
    rows = [{**task, "status": "ok", "auroc": 0.7} for task in plan["pilot"]]
    selected = freeze_models(rows, smoke)
    assert all(
        choice["candidate"] == 0 for models in selected.values() for choice in models.values()
    )
    first = rows[0]
    first["status"] = "failed"
    assert first["model"] not in freeze_models(rows, smoke)[first["generator"]]


def test_scaling_uses_training_only(smoke):
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(32, 8))
    y = np.tile([0, 1], 16)
    for name in ("logistic", "mlp"):
        spec = smoke["models"][name]
        model = build_model(name, spec["fixed"] | spec["grid"][0], 91).fit(x, y)
        scaler = model.scaler if name == "mlp" else model["standardscaler"]
        np.testing.assert_allclose(scaler.mean_, x.mean(axis=0))
        assert scaler.n_samples_seen_ == 32


def test_failure_skip_and_partial_record_coverage(monkeypatch, smoke, tmp_path):
    def pseudo_pilot(world, train, task, deadline):
        return {"auroc": 0.7, "brier": 0.2, "fit_seconds": 0.0, "score_seconds": 0.0}

    def unavailable(*args):
        raise RuntimeError("injected fixture error")

    monkeypatch.setattr(runner, "pilot_work", pseudo_pilot)
    monkeypatch.setattr(runner, "fit_model", unavailable)
    smoke["compute"]["max_study_fits"] = 1
    summary_path, status = runner.run_experiment(smoke, ROOT / "configs/smoke.yaml", tmp_path)
    assert status == "incomplete"
    summary = read_json(summary_path)
    assert summary["coverage"]["fits"] == {
        "planned": 72,
        "missing": 0,
        "ok": 0,
        "failed": 1,
        "skipped": 71,
    }
    assert summary["coverage"]["evaluations"]["skipped"] == 96
    assert all(effect["complete_pairs"] == 0 for effect in summary["primary_auroc_contrasts"])
    run = run_directory(tmp_path)
    assert read_rows(run / "fits.jsonl")[0]["error_type"] == "RuntimeError"
    assert (run / "report" / "performance.png").read_bytes().startswith(b"\x89PNG")
    assert (run / "report" / "shift-tails.png").read_bytes().startswith(b"\x89PNG")
    assert len(collect(run).summary()["incomplete_conditions"]) == 72 + 96
    first = read_rows(run / "fits.jsonl")[0]
    with pytest.raises(ValueError, match="duplicate"):
        coverage([{"id": first["id"]}], [first, first], "fits")
    assert coverage([{"id": first["id"]}], [], "fits")[0]["status"] == "missing"
