"""Plan, run and checkpoint independent paired worlds."""

import platform
import tempfile
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch
from threadpoolctl import threadpool_info, threadpool_limits

from .conditions import audit_world, blocks, conditions, plan_run, thresholds, training_input
from .generators import SCHEMA
from .metrics import evaluate
from .models import predict
from .records import append, digest, file_digest, read_rows, write_json
from .splits import make_world
from .train import (
    DeadlineExceeded,
    before_deadline,
    estimate_runtime,
    fit_model,
    freeze_models,
    pilot_work,
)


def provenance(config, config_path):
    package = Path(__file__).parent
    root = Path(config_path).resolve().parent.parent
    sources = {path.name: file_digest(path) for path in sorted(package.glob("*.py"))}
    return {
        "fingerprints": {
            "config_sha256": digest(config),
            "schema_sha256": digest(SCHEMA),
            "generator_sha256": sources["generators.py"],
            "source_sha256": digest(sources),
            "lock_sha256": file_digest(root / "uv.lock"),
            "protocol_sha256": file_digest(root / "docs" / "protocol.md"),
        },
        "sources": sources,
        "runtime": {
            "python": platform.python_version(),
            "system": platform.system(),
            "architecture": platform.machine(),
            "versions": {
                name: version(name)
                for name in ("numpy", "scipy", "scikit-learn", "torch", "matplotlib", "pyyaml")
            },
            "numerical_threads": config["compute"]["threads"],
            "torch_interop_threads": torch.get_num_interop_threads(),
            "numpy_sklearn_pools": [
                {key: pool[key] for key in ("internal_api", "num_threads", "version")}
                for pool in threadpool_info()
            ],
            "device": "cpu",
        },
    }


def failure(error):
    return {
        "status": "failed",
        "reason": "deadline_during_work" if isinstance(error, DeadlineExceeded) else "exception",
        "error_type": type(error).__name__,
        "error_message": str(error),
    }


def pilot(run, config, plan, deadline):
    attempted = 0
    baseline = conditions(config)[2]
    for seed, generator in blocks(config, "pilot"):
        world = make_world(seed, generator, config)
        audit = audit_world(seed, generator, world, config, "pilot")
        append(run / "data.jsonl", audit)
        training, _ = training_input(world, baseline)
        for task in plan["pilot"]:
            if (task["seed"], task["generator"]) != (seed, generator):
                continue
            start = perf_counter()
            if start >= deadline:
                result = {"status": "skipped", "reason": "wall_budget"}
            elif attempted >= config["compute"]["max_pilot_fits"]:
                result = {"status": "skipped", "reason": "fit_budget"}
            else:
                attempted += 1
                try:
                    result = {"status": "ok", **pilot_work(world, training, task, deadline)}
                except Exception as error:
                    result = failure(error)
            append(
                run / "pilot.jsonl",
                {
                    **task,
                    **result,
                    "seconds": perf_counter() - start,
                    "train_sha256": audit["training"][baseline.key]["split_sha256"],
                    "validation_sha256": audit["validation"]["split_sha256"],
                },
            )
    rows = read_rows(run / "pilot.jsonl")
    choices = freeze_models(rows, config)
    budget = estimate_runtime(rows, choices, plan, config)
    return choices, budget


def study(run, config, plan, choices, deadline):
    attempted = 0
    schedule = {condition.key: condition for condition in conditions(config)}
    for seed, generator in blocks(config, "study"):
        world = make_world(seed, generator, config)
        audit = audit_world(seed, generator, world, config, "study")
        append(run / "data.jsonl", audit)
        data = {key: training_input(world, cond)[0] for key, cond in schedule.items()}
        test_audits = {row["shift"]: row for row in audit["tests"]}
        deciles = thresholds(world)
        for task in plan["fits"]:
            if (task["seed"], task["generator"]) != (seed, generator):
                continue
            start = perf_counter()
            model = None
            selection = choices[generator].get(task["model"])
            if selection is None:
                result = {"status": "skipped", "reason": "pilot_incomplete"}
            elif start >= deadline:
                result = {"status": "skipped", "reason": "wall_budget"}
            elif attempted >= config["compute"]["max_study_fits"]:
                result = {"status": "skipped", "reason": "fit_budget"}
            else:
                attempted += 1
                try:
                    with before_deadline(deadline):
                        model = fit_model(
                            task["model"],
                            selection["parameters"],
                            task["fit_seed"],
                            data[task["condition"]],
                        )
                    result = {"status": "ok"}
                except Exception as error:
                    result = failure(error)
            append(
                run / "fits.jsonl",
                {
                    **task,
                    **result,
                    "seconds": perf_counter() - start,
                    "candidate": selection["candidate"] if selection else None,
                    "train_sha256": audit["training"][task["condition"]]["split_sha256"],
                },
            )
            scores = (row for row in plan["evaluations"] if row["fit_id"] == task["id"])
            for score in scores:
                start = perf_counter()
                if result["status"] != "ok":
                    outcome = {"status": "skipped", "reason": f"fit_{result['status']}"}
                elif start >= deadline:
                    outcome = {"status": "skipped", "reason": "wall_budget"}
                else:
                    try:
                        with before_deadline(deadline):
                            split = world.tests[score["shift"]]
                            outcome = {
                                "status": "ok",
                                **evaluate(split, predict(model, split.x), deciles),
                            }
                    except Exception as error:
                        outcome = failure(error)
                append(
                    run / "evaluations.jsonl",
                    {
                        **score,
                        **outcome,
                        "seconds": perf_counter() - start,
                        "test_sha256": test_audits[score["shift"]]["split_sha256"],
                    },
                )


def run_experiment(config, config_path, output):
    from .reporting import collect, rebuild

    start = perf_counter()
    deadline = start + config["compute"]["max_seconds"]
    output = Path(output).resolve()
    (output / "runs").mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=f"{config['profile']}-", dir=output / "runs"))
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        plan = plan_run(config)
        write_json(run / "plan.json", plan)
        write_json(run / "resolved-config.json", config)
        write_json(run / "provenance.json", provenance(config, config_path))
        choices, budget = pilot(run, config, plan, deadline)
        pilot_elapsed = perf_counter() - start
        write_json(run / "frozen-models.json", choices)
        write_json(run / "runtime-estimate.json", budget)
        study(run, config, plan, choices, deadline)
        elapsed = perf_counter() - start
    results = collect(run)
    rebuild(results, run / "report")
    summary = results.summary()
    summary.update(
        {
            "run_directory": str(run.relative_to(output)),
            "runtime_seconds": {
                "pilot_stage": pilot_elapsed,
                "study_stage": elapsed - pilot_elapsed,
                "fit_and_evaluation_pipeline": elapsed,
                "through_rebuild": perf_counter() - start,
            },
            "pilot_runtime_estimate": budget,
        }
    )
    write_json(run / "run-summary.json", summary)
    summary_path = output / "run-summary.json"
    write_json(summary_path, summary)
    return summary_path, summary["status"]
