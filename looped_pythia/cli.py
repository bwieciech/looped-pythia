import argparse
from pathlib import Path

from looped_pythia.config import ExperimentConfig
from looped_pythia.experiment import run_experiment
from looped_pythia.report import export_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=("smoke", "full", "replay"), nargs="?", default="smoke"
    )
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--microbatch", type=int, choices=(1, 2), default=2)
    parser.add_argument(
        "--gate-mode", choices=("budgeted", "unconstrained"), default="budgeted"
    )
    options = parser.parse_args()
    path = options.output
    if options.mode != "replay":
        config = ExperimentConfig(
            mode=options.mode,
            microbatch=options.microbatch,
            gate_mode=options.gate_mode,
        )
        path = run_experiment(config, path)
    print(export_report(path) / "comparison.md")
