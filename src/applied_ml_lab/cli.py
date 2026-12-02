"""Offline training, validation and rebuild commands."""

import argparse
import json
from pathlib import Path

from .records import run_directory, write_json


def path_arg(parser, name, default=None):
    if default is None:
        parser.add_argument(name, type=Path)
    else:
        parser.add_argument(name, type=Path, default=Path(default))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="aml-lab")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run a locked local profile")
    path_arg(run, "--config", "configs/smoke.yaml")
    path_arg(run, "--output", "artifacts")
    validate = commands.add_parser("validate", help="validate records and check coverage")
    path_arg(validate, "run")
    render = commands.add_parser("rebuild", help="rebuild figures and tables without fitting")
    path_arg(render, "run")
    render.add_argument("--output", type=Path, required=True)
    repeat = commands.add_parser("compare", help="verify same-platform deterministic results")
    path_arg(repeat, "left")
    path_arg(repeat, "right")
    repeat.add_argument("--evidence", type=Path)
    args = parser.parse_args(argv)

    if args.command == "run":
        from .config import load_config
        from .runner import run_experiment

        summary, status = run_experiment(load_config(args.config), args.config, args.output)
        print(f"Run summary ({status}): {summary}")
        return 0 if status == "complete" else 1

    from .reporting import collect, compare, rebuild

    if args.command == "compare":
        comparison = compare(run_directory(args.left), run_directory(args.right))
        if args.evidence:
            args.evidence.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.evidence, comparison)
        print(json.dumps(comparison))
        return 0
    results = collect(run_directory(args.run))
    if args.command == "rebuild":
        rebuild(results, args.output)
        print(args.output.resolve())
        return 0
    summary = results.summary()
    print(
        json.dumps(
            {key: summary[key] for key in ("profile", "status", "coverage", "worlds")}, indent=2
        )
    )
    return 0 if summary["status"] == "complete" else 1
