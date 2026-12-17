"""Small command-line interface; math modules contain no I/O."""

import argparse
import json
from pathlib import Path

from gabriel_rank.experiments.config import read_config
from gabriel_rank.experiments.runner import EXPERIMENTS, REFERENCE, publish, run_experiment


def main():
    parser = argparse.ArgumentParser(description="Gabriel rank selection research")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, default in (
        ("reproduce", EXPERIMENTS / "01_reproduction/config.yaml"),
        ("benchmark", EXPERIMENTS / "02_noise_robustness/config.yaml"),
    ):
        p = sub.add_parser(name)
        p.add_argument("--config", type=Path, default=default)
        p.add_argument("--reps", type=int)
        p.add_argument("--seed", type=int)
        p.add_argument("--workers", type=int, default=1)
        p.add_argument("--output")
        p.add_argument(
            "--resume", help="Existing run directory, same code and scientific config"
        )
        p.add_argument(
            "--allow-unvalidated",
            action="store_true",
            help="Diagnostic Gaussian computation only; never marks validation passed",
        )
    p = sub.add_parser("publish")
    p.add_argument("--input", required=True, type=Path)
    p = sub.add_parser("report")
    p.add_argument("--input", required=True)
    p.add_argument("--output", help="Must not already exist")
    p = sub.add_parser("validate")
    p.add_argument("--reference", default=REFERENCE / "author2024.json")
    p.add_argument("--output", help="Optional new JSON path for parity comparison")
    args = parser.parse_args()
    try:
        if args.command in ("reproduce", "benchmark"):
            config = read_config(args.config)
            if args.seed is not None:
                config["seed"] = args.seed
            expected = "reproduction" if args.command == "reproduce" else "extension"
            if config["stage"] != expected:
                raise ValueError("Command and configuration stage do not match")
            run = run_experiment(
                config,
                reps=args.reps,
                output=args.output,
                resume=args.resume,
                workers=args.workers,
                allow_unvalidated=args.allow_unvalidated,
            )
            if (
                args.output is None
                and args.seed is None
                and args.resume is None
                and args.reps in (None, config["repetitions"])
                and args.config
                == EXPERIMENTS
                / ("01_reproduction" if expected == "reproduction" else "02_noise_robustness")
                / "config.yaml"
            ):
                publish(run)
        elif args.command == "publish":
            publish(args.input)
        elif args.command == "report":
            from gabriel_rank.analysis.report import report

            print(report(args.input, args.output))
        else:
            from gabriel_rank.validation import compare_reference

            result = compare_reference(args.reference)
            content = json.dumps(result, indent=2)
            if args.output:
                with open(args.output, "x") as f:
                    f.write(content + "\n")
            print(content)
    except (ValueError, FileNotFoundError, FileExistsError, AssertionError) as exc:
        parser.error(str(exc))
