"""Validate saved records, rebuild outputs and compare independent reruns."""

import csv
from collections import Counter
from dataclasses import dataclass
from math import isclose

from .conditions import plan_run
from .config import validate
from .records import digest, read_json, read_rows, write_json
from .stats import MEASURES, cell_averages, paired_effects

KINDS = {"pilot": "pilot", "fits": "fits", "evaluations": "evaluations"}
STATUSES = ("ok", "failed", "skipped", "missing")


def coverage(planned, observed, kind):
    expected = {task["id"]: task for task in planned}
    by_id = {}
    for row in observed:
        key = row["id"]
        if key not in expected or key in by_id:
            raise ValueError(f"{kind}: unknown or duplicate ID {key}")
        if any(row.get(field) != value for field, value in expected[key].items()):
            raise ValueError(f"{kind}: plan mismatch for {key}")
        if row.get("status") not in STATUSES[:-1]:
            raise ValueError(f"{kind}: invalid observed status for {key}")
        by_id[key] = row
    return [
        by_id.get(task["id"], {**task, "status": "missing", "reason": "no_checkpoint"})
        for task in planned
    ]


def group_coverage(rows):
    counts = Counter(row["status"] for row in rows)
    return {"planned": len(rows), **{status: counts[status] for status in STATUSES}}


def check_data(rows, config):
    keys = [(row["phase"], row["seed"], row["generator"]) for row in rows]
    expected = {
        (phase, seed, generator)
        for phase in ("pilot", "study")
        for seed in config[f"{phase}_seeds"]
        for generator in config["generators"]
    }
    if len(set(keys)) != len(keys) or set(keys) - expected:
        raise ValueError("Unexpected or duplicate data manifest entry")
    for row in rows:
        claimed = row["world_sha256"]
        if digest({key: value for key, value in row.items() if key != "world_sha256"}) != claimed:
            raise ValueError("World fingerprint disagrees with data manifest")
    return dict(zip(keys, rows, strict=True)), len(expected)


def check_links(rows, audits):
    fits = {row["id"]: row for row in rows["fits"]}
    for kind, entries in rows.items():
        phase = "pilot" if kind == "pilot" else "study"
        for row in entries:
            if row["status"] == "missing":
                continue
            audit = audits[(phase, row["seed"], row["generator"])]
            if kind == "evaluations":
                split = next(test for test in audit["tests"] if test["shift"] == row["shift"])
                if row["test_sha256"] != split["split_sha256"]:
                    raise ValueError(f"Wrong test fingerprint for {row['id']}")
                if row["status"] == "ok" and (
                    fits[row["fit_id"]]["status"] != "ok"
                    or row["all_n"] != split["n"]
                    or row["all_prevalence"] != split["prevalence"]
                    or any(key not in row for key in MEASURES)
                ):
                    raise ValueError(f"Inconsistent test outcome for {row['id']}")
                continue
            condition = row.get("condition", "n4000-noise00")
            if row["train_sha256"] != audit["training"][condition]["split_sha256"]:
                raise ValueError(f"Wrong training fingerprint for {row['id']}")
            if kind == "pilot" and row["validation_sha256"] != audit["validation"]["split_sha256"]:
                raise ValueError(f"Wrong validation fingerprint for {row['id']}")


@dataclass
class Results:
    config: dict
    provenance: dict
    rows: dict
    data: dict
    worlds_expected: int
    primary: list
    cells: list

    def summary(self):
        counts = {kind: group_coverage(rows) for kind, rows in self.rows.items()}
        incomplete = [
            {"stage": kind, "id": row["id"], "status": row["status"], "reason": row["reason"]}
            for kind, rows in self.rows.items()
            for row in rows
            if row["status"] != "ok"
        ]
        fingerprints = {
            **self.provenance["fingerprints"],
            "data_sha256": digest([self.data[key]["world_sha256"] for key in sorted(self.data)]),
        }
        all_present = len(self.data) == self.worlds_expected
        return {
            "profile": self.config["profile"],
            "status": "complete" if not incomplete and all_present else "incomplete",
            "fingerprints": fingerprints,
            "resolved_config": self.config,
            "runtime": self.provenance["runtime"],
            "coverage": counts,
            "worlds": {"recorded": len(self.data), "planned": self.worlds_expected},
            "incomplete_conditions": incomplete,
            "primary_auroc_contrasts": [
                {key: value for key, value in row.items() if key != "seed_effects"}
                for row in self.primary
            ],
            "exploratory_cells": self.cells,
        }


def collect(run):
    config = read_json(run / "resolved-config.json")
    provenance = read_json(run / "provenance.json")
    if digest(config) != provenance["fingerprints"]["config_sha256"]:
        raise ValueError("Resolved configuration fingerprint disagrees with provenance")
    validate(config)
    plan = read_json(run / "plan.json")
    if plan_run(config) != plan:
        raise ValueError("Saved plan disagrees with the resolved configuration")
    rows = {
        kind: coverage(plan[section], read_rows(run / f"{kind}.jsonl"), kind)
        for kind, section in KINDS.items()
    }
    audits, expected = check_data(read_rows(run / "data.jsonl"), config)
    check_links(rows, audits)
    return Results(
        config,
        provenance,
        rows,
        audits,
        expected,
        paired_effects(rows["evaluations"], config),
        cell_averages(rows["evaluations"]),
    )


def write_csv(path, rows, fields):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def rebuild(results, output):
    from .plots import plot_performance, plot_tails

    output.mkdir(parents=True, exist_ok=True)
    summary = results.summary()
    primary = summary["primary_auroc_contrasts"]
    cells = results.cells
    seeds = [row for result in results.primary for row in result["seed_effects"]]
    write_csv(output / "primary-effects.csv", primary, list(primary[0]))
    write_csv(output / "paired-seeds.csv", seeds, ["contrast", "seed", "effect"])
    write_csv(output / "exploratory-cells.csv", cells, list(cells[0]))
    write_csv(
        output / "incomplete-conditions.csv",
        summary["incomplete_conditions"],
        ["stage", "id", "status", "reason"],
    )
    write_json(output / "results.json", summary)
    plot_performance(cells, output / "performance.png")
    plot_tails(cells, output / "shift-tails.png")


def compare(left, right):
    left_data, right_data = collect(left), collect(right)
    a, b = left_data.summary(), right_data.summary()
    if a["status"] != "complete" or b["status"] != "complete":
        raise ValueError("A repeat requires two complete runs")
    if a["fingerprints"] != b["fingerprints"]:
        raise ValueError("A repeat requires identical input fingerprints")
    tolerance = left_data.config["repeat_absolute_tolerance"]
    max_delta = 0.0
    compared = 0

    def compare_values(a, b, where):
        nonlocal max_delta, compared
        if isinstance(a, float) and isinstance(b, float):
            if not isclose(a, b, abs_tol=tolerance, rel_tol=0.0):
                raise ValueError(f"{where}: {a} differs from {b} above {tolerance:g}")
            max_delta = max(max_delta, abs(a - b))
            compared += 1
        elif isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
            for key in a:
                compare_values(a[key], b[key], f"{where}.{key}")
        elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                compare_values(x, y, f"{where}[{i}]")
        elif type(a) is not type(b) or a != b:
            raise ValueError(f"{where}: value differs")

    compare_values(read_json(left / "plan.json"), read_json(right / "plan.json"), "plan")
    compare_values(
        read_json(left / "frozen-models.json"),
        read_json(right / "frozen-models.json"),
        "frozen_models",
    )
    timing = {"seconds", "fit_seconds", "score_seconds"}
    for kind in KINDS:
        a_rows = [{k: v for k, v in row.items() if k not in timing} for row in left_data.rows[kind]]
        b_rows = [
            {k: v for k, v in row.items() if k not in timing} for row in right_data.rows[kind]
        ]
        compare_values(a_rows, b_rows, kind)
    compare_values(left_data.primary, right_data.primary, "primary")
    compare_values(left_data.cells, right_data.cells, "exploratory")
    return {
        "absolute_tolerance": tolerance,
        "maximum_absolute_delta": max_delta,
        "numeric_values_compared": compared,
    }
