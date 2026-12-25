import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import matplotlib.pyplot as plt
import pandas as pd

from looped_pythia import (
    ExperimentConfig,
    comparison_table,
    comparison_text,
    export_report,
    plot_validation,
    plot_gate_strip,
    probe_table,
)
from looped_pythia.cli import main


def records():
    matrix = []
    for index, cell in enumerate("ABCDEFGHHH"):
        rate = [0, 1, 0, 1, 0.5, 0, 1, 0.3, 0.4, 0.5][index]
        policy = "ordinary" if cell in "AB" else "fixed" if cell in "CD" else "gated"
        matrix.append(
            dict(
                cell=cell,
                seed=94 + index if cell == "H" else None,
                train_policy=policy,
                loss=index + 1,
                perplexity=10 * (index + 1),
                repeat_rate=rate,
                depth=6 + 2 * rate,
                tokens_per_second=100 + index,
                execution="packed" if cell in "EH" else "dense",
                peak_bytes=2**20,
                threshold=0.42,
                ties=2,
                score_std=0.0,
                collapsed=True,
                saturation_fraction=0.01,
                uncalibrated_rate=0.8,
            )
        )
    duration = dict(ordinary=1.0, fixed=3.0, gated=2.0)
    return dict(
        matrix=matrix,
        manifest=dict(
            training_seconds=duration,
            random_rate=0.4,
            split="validation",
            settings=dict(config=dict(mode="smoke"), device="cpu"),
        ),
        validation=[
            dict(
                train_policy=key,
                seconds=step * seconds,
                tokens=step * 2048,
                loss=3 - step,
            )
            for key, seconds in duration.items()
            for step in (0, 1)
        ],
        routes=[
            dict(position=0, text="The", score=0.5, threshold=0.42, repeat=True),
            dict(position=1, text=" editor", score=0.3, threshold=0.42, repeat=False),
        ],
        probe=[
            dict(
                cell=row["cell"],
                seed=row["seed"],
                log_is=-1.0,
                log_are=-2.0,
                ratio=2.718,
                single_token=True,
            )
            for row in matrix
        ],
    )


class TestReport(TestCase):
    def test_summary_separates_h_sample_spread_and_flags_gap_in_points(self):
        # given
        results = records()
        # when
        table = comparison_table(results)
        text = comparison_text(results)
        # then
        self.assertEqual(list(table.index), list("ABCDEFGH"))
        row = table.loc["H"]
        for field, value in dict(
            loss=9,
            loss_sd=1,
            perplexity=90,
            perplexity_sd=10,
            repeat_rate=0.4,
            repeat_rate_sd=0.1,
            tokens_per_second=108,
            depth=6.8,
            training_seconds=2.0,
            ppl_vs_A_percent=800,
            ppl_vs_D_percent=125,
        ).items():
            self.assertAlmostEqual(row[field], value)
        self.assertEqual(probe_table(results).seed.tail(3).tolist(), [101, 102, 103])
        for phrase in [
            "-4.00000 nats",
            "+10.00 percentage points",
            "Budget-mismatched",
            "collapse flag True",
            "saturation 1.00%",
            "80.00%",
            "Smoke",
            "40.00%",
            "1.00000 nats",
            "10.000 perplexity",
        ]:
            self.assertIn(phrase, text)
        results["matrix"][4]["repeat_rate"] = 0.39
        self.assertIn("Within two", comparison_text(results))

    def test_plots_use_real_tokens_scores_and_overlap_only(self):
        # given
        results = records()
        # when
        figure = plot_validation(results)
        strip = plot_gate_strip(results)
        self.addCleanup(plt.close, figure)
        self.addCleanup(plt.close, strip)
        # then
        self.assertEqual(figure.axes[1].get_xlim(), (0.0, 1.0))
        for axis in figure.axes:
            self.assertEqual(len(axis.lines), 3)
            self.assertEqual(axis.lines[0].get_ydata().tolist(), [3, 2])
        self.assertEqual(figure.axes[0].lines[0].get_xdata().tolist(), [0, 2048])
        self.assertEqual(figure.axes[1].lines[1].get_xdata().tolist(), [0.0, 3.0])
        labels = [label.get_text() for label in strip.axes[0].texts]
        self.assertEqual(
            labels[:6], ["The", "0.5000", "repeat", "·editor", "0.3000", "skip"]
        )
        self.assertIn("0.4200", labels[-1])
        self.assertEqual(figure.axes[0].get_xlabel(), "Training input tokens")
        self.assertEqual(figure.axes[1].get_xlabel(), "Training time (s)")
        self.assertEqual(figure.axes[0].get_ylabel(), "Validation loss (nats / target)")

    def test_replay_exports_raw_and_summary_without_training(self):
        # given
        results = records()
        with TemporaryDirectory() as output:
            path = Path(output)
            (path / "manifest.json").write_text(json.dumps(results.pop("manifest")))
            (path / "results.json").write_text(json.dumps(results))
            # when
            with (
                patch("sys.argv", ["looped-pythia", "replay", "--output", output]),
                patch("looped_pythia.cli.run_experiment") as runner,
                patch("builtins.print"),
            ):
                main()
            original = (path / "summary.csv").read_bytes()
            export_report(path)
            # then
            runner.assert_not_called()
            self.assertEqual(original, (path / "summary.csv").read_bytes())
            for name, count in dict(
                summary=8, validation=6, matrix=10, routes=2, probe=10
            ).items():
                self.assertEqual(len(pd.read_csv(path / f"{name}.csv")), count)
            raw = pd.read_csv(path / "matrix.csv")
            self.assertEqual(raw.seed.tail(3).tolist(), [101, 102, 103])
            self.assertEqual(raw.columns.tolist(), list(results["matrix"][0]))
            for name in ("gate-strip.svg", "validation-curves.svg", "comparison.md"):
                self.assertGreater((path / name).stat().st_size, 200)

    def test_matched_mean_does_not_hide_unmatched_draw(self):
        # given
        results = records()
        results["matrix"][4]["repeat_rate"] = 0.4
        # when
        text = comparison_text(results)
        # then
        self.assertIn("Within two percentage points", text)
        self.assertIn(
            "Seed 103 repeated 50.00% of positions. E minus this draw was -10.00 percentage points. **Budget-mismatched.**",
            text,
        )
        self.assertEqual(text.count("Budget-mismatched"), 2)

    def test_cli_passes_profile_microbatch_and_directory_to_runner(self):
        # given
        cases = [
            ([], ExperimentConfig(), "runs"),
            (
                ["--gate-mode", "budgeted", "--microbatch", "2"],
                ExperimentConfig(),
                "runs",
            ),
            (
                ["full", "--output", "here", "--microbatch", "1"],
                ExperimentConfig(mode="full", microbatch=1),
                "here",
            ),
            (
                ["full", "--gate-mode", "unconstrained"],
                ExperimentConfig(mode="full", gate_mode="unconstrained"),
                "runs",
            ),
        ]
        for arguments, config, directory in cases:
            with (
                self.subTest(arguments=arguments),
                patch("sys.argv", ["looped-pythia", *arguments]),
                patch("looped_pythia.cli.run_experiment") as runner,
                patch("looped_pythia.cli.export_report") as export,
                patch("builtins.print"),
            ):
                # when
                main()
                # then
                runner.assert_called_once_with(config, Path(directory))
                export.assert_called_once_with(runner.return_value)

    def test_comparison_quantifies_speed_peak_memory_and_small_mismatch(self):
        # given
        results = records()
        results["manifest"]["split"] = "test"
        results["manifest"]["settings"]["config"]["mode"] = "full"
        for row in results["matrix"]:
            if row["cell"] != "E":
                row["threshold"] = 0.7
            else:
                row["repeat_rate"] = 0.425
        # when
        text = comparison_text(results)
        table = comparison_table(results)
        # then
        self.assertIn(
            "gap against the H mean is +2.50 percentage points. **Budget-mismatched",
            text,
        )
        self.assertIn("The repeat budgets differ", text)
        self.assertIn("and 10.00 percentage points", text)
        self.assertIn("Gate threshold 0.420000", text)
        self.assertIn("+4.0% against A and +1.0% against D", text)
        self.assertIn("| 104.0 | packed | 1.0 | 2.00 |", text)
        self.assertNotIn("Smoke uses", text)
        self.assertEqual(table.at["E", "peak_bytes"], 2**20)
        self.assertEqual(table.at["E", "execution"], "packed")
        self.assertEqual(table.at["A", "execution"], "dense")

    def test_constant_routes_are_distinct_from_constant_scores(self):
        for rate, action in [(0.0, "skipped"), (1.0, "repeated")]:
            # given
            results = records()
            results["manifest"]["settings"]["config"]["gate_mode"] = "unconstrained"
            results["manifest"]["random_rate"] = rate
            gate = next(row for row in results["matrix"] if row["cell"] == "E")
            gate.update(repeat_rate=rate, inputs=288512, collapsed=False, score_std=0.1)
            # when
            text = comparison_text(results)
            # then
            self.assertIn("Unconstrained gate", text)
            self.assertIn(f"The gate {action} every position", text)
            self.assertIn(
                f"E repeated {int(288512*rate):,} of 288,512 positions.", text
            )
            self.assertIn("score collapse flag False", text)
            self.assertIn("H is deterministic", text)
