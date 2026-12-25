from contextlib import ExitStack
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch, Mock

import torch
import json
from pathlib import Path

from looped_pythia import ExperimentConfig, run_experiment, load_results
from looped_pythia.data import Split
from tests.fixtures import prepared, tiny, Tokenizer


class TestExperiment(TestCase):
    def test_full_protocol_freezes_before_test_and_keeps_raw_records(self):
        # given
        config = ExperimentConfig(mode="full", device="cuda")
        data = prepared()
        data.mode = "full"
        data.order = torch.arange(4000)
        test_split = Split(torch.ones(8, 256, dtype=torch.long), 2048, batch_size=[])
        phases = []
        scored = []

        def train(config, data, policy, path, initial):
            self.assertEqual(initial, None if policy == "ordinary" else "same")
            phases.append(policy)
            return dict(
                initial="same",
                seconds=8.0,
                validation=[
                    dict(
                        step=step,
                        calibration={},
                        threshold=0.1 if step == 500 else 0.6,
                        repeat_rate=0.45 if step == 500 else 0.3,
                    )
                    for step in config.validation_steps
                ],
            )

        def read_test(name, tokenizer):
            phases.append(name)
            manifest = next(Path(output).glob("full-*/manifest.json"))
            frozen = json.loads(manifest.read_text())
            self.assertEqual(frozen["threshold"], 0.1)
            self.assertEqual(frozen["random_rate"], 0.45)
            return test_split

        def score(model, blocks, config, policy, seed, rate):
            torch.testing.assert_close(blocks, test_split.blocks)
            self.assertEqual(rate, 0.45 if policy == "random" else None)
            scored.append((policy, seed))
            return {}

        with (
            TemporaryDirectory() as output,
            patch.multiple(
                "looped_pythia.experiment",
                settings=Mock(return_value={}),
                train_arm=train,
                read_split=read_test,
                load_model=Mock(),
                load_tokenizer=Mock(),
                restore=Mock(),
                configure_precision=Mock(),
                score=score,
                benchmark=Mock(return_value={}),
                probe=lambda *args: {"strip": []},
            ),
        ):
            # when
            path = run_experiment(
                config,
                output,
                data=data,
                inspection={"examples": {"one": {}, "two": {}}},
            )
            results = load_results(path)
            # then
            self.assertEqual(phases, ["ordinary", "fixed", "gated", "test"])
            self.assertEqual(results["manifest"]["split"], "test")
            self.assertEqual(len(results["validation"]), 18)
            self.assertEqual(len(results["probe"]), 12)
            self.assertEqual(
                scored, [(row["eval_policy"], row["seed"]) for row in results["matrix"]]
            )
            self.assertCountEqual(
                [
                    (row["cell"], row["train_policy"], row["eval_policy"], row["seed"])
                    for row in results["matrix"]
                ],
                [
                    ("A", "ordinary", "one", None),
                    ("B", "ordinary", "two", None),
                    ("C", "fixed", "one", None),
                    ("D", "fixed", "two", None),
                    ("E", "gated", "learned", None),
                    ("F", "gated", "one", None),
                    ("G", "gated", "two", None),
                    *[("H", "gated", "random", seed) for seed in (101, 102, 103)],
                ],
            )

    def test_tiny_end_to_end_smoke(self):
        # given
        config = ExperimentConfig(device="cpu")
        with TemporaryDirectory() as output, ExitStack() as stack:
            for name in ("experiment", "train", "probe"):
                stack.enter_context(
                    patch(f"looped_pythia.{name}.load_model", side_effect=tiny)
                )
            for name in ("experiment", "probe"):
                stack.enter_context(
                    patch(
                        f"looped_pythia.{name}.load_tokenizer", return_value=Tokenizer()
                    )
                )
            stack.enter_context(
                patch(
                    "looped_pythia.experiment.benchmark",
                    return_value=dict(seconds=[1.0]),
                )
            )
            reader = stack.enter_context(patch("looped_pythia.experiment.read_split"))
            stack.enter_context(patch("looped_pythia.experiment.gc.collect"))
            # when
            path = run_experiment(config, output, data=prepared())
            results = load_results(path)
            # then
            reader.assert_not_called()
            self.assertEqual(len(results["validation"]), 6)
            self.assertEqual(len(results["routes"]), 5)
            self.assertEqual(len(results["matrix"]), 10)
            self.assertEqual(results["manifest"]["split"], "validation")
            self.assertEqual(len(list(path.glob("*.pt"))), 3)
            for row in results["matrix"]:
                self.assertEqual(row["targets"], 40)
                if row["cell"] in "ACF":
                    self.assertEqual(row["repeat_rate"], 0)
                if row["cell"] in "BDG":
                    self.assertEqual(row["repeat_rate"], 1)

    def test_full_requires_gpu_before_data(self):
        # given
        config = ExperimentConfig(mode="full", device="cpu")
        # when / then
        with (
            patch("looped_pythia.experiment.prepare_data") as prepare,
            self.assertRaises(ValueError),
        ):
            run_experiment(config)
        prepare.assert_not_called()

    def test_incompatible_configs_have_distinct_directories(self):
        # given
        from pathlib import Path

        data = prepared()
        with (
            TemporaryDirectory() as output,
            patch(
                "looped_pythia.experiment.training_runs", side_effect=InterruptedError
            ),
        ):
            folder = Path(output) / "nested"
            # when
            for size in (1, 2):
                with self.assertRaises(InterruptedError):
                    run_experiment(
                        ExperimentConfig(device="cpu", microbatch=size),
                        folder,
                        data=data,
                        inspection={"examples": {}},
                    )
            # then
            manifests = list(folder.glob("smoke-*/manifest.json"))
            self.assertEqual(len(manifests), 2)
            self.assertEqual(
                {
                    json.loads(path.read_text())["settings"]["config"]["microbatch"]
                    for path in manifests
                },
                {1, 2},
            )
