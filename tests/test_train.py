from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from looped_pythia.config import ExperimentConfig
from looped_pythia.checkpoint import restore, save
from looped_pythia.optimization import components, multiplier, update
from looped_pythia.train import train_arm
from tests.fixtures import tiny, prepared


class Short(ExperimentConfig):
    @property
    def validation_steps(self):
        return (0, 1, 2)


class TestTrain(TestCase):
    def test_optimizer_parameters_and_schedule(self):
        # given
        model = tiny()
        config = ExperimentConfig(mode="full", device="cpu")
        # when
        groups = components(model, config)["optimizer"].param_groups
        parameters = [
            id(parameter) for group in groups for parameter in group["params"]
        ]
        # then
        self.assertCountEqual(
            parameters, [id(parameter) for parameter in model.parameters()]
        )
        self.assertEqual([group["initial_lr"] for group in groups], [2e-5, 5e-4])
        self.assertEqual([group["weight_decay"] for group in groups], [0.01, 0.0])
        self.assertEqual(groups[0]["betas"], (0.9, 0.95))
        self.assertEqual(
            [multiplier(step, config) for step in (0, 24, 25, 499, 500)],
            [1 / 25, 1, 475 / 476, 1 / 476, 0],
        )

    def test_interruption_restores_draws_order_learning_rates_and_exact_weights(self):
        # given
        config = Short(device="cpu")
        data = prepared()

        def interrupt(path, model, state, generator, progress):
            save(path, model, state, generator, progress)
            if progress["step"] == 1:
                raise InterruptedError

        with (
            TemporaryDirectory() as directory,
            patch("looped_pythia.train.load_model", side_effect=tiny),
            patch(
                "looped_pythia.train.timestamp", side_effect=[1.0, 3.0, 5.0, 8.0] * 2
            ) as clock,
        ):
            first, second = Path(directory) / "first.pt", Path(directory) / "second.pt"
            # when
            uninterrupted = train_arm(config, data, "gated", first)
            with (
                patch("looped_pythia.train.save", side_effect=interrupt),
                self.assertRaises(InterruptedError),
            ):
                train_arm(config, data, "gated", second)
            resumed = train_arm(config, data, "gated", second)
            # then
            self.assertEqual(resumed["training"], uninterrupted["training"])
            self.assertEqual([row["step"] for row in resumed["validation"]], [0, 1, 2])
            self.assertEqual(resumed["initial"], uninterrupted["initial"])
            self.assertEqual(len(resumed["initial"]), 64)
            self.assertEqual(
                resumed["identity"],
                dict(
                    policy="gated",
                    config=config.model_dump(exclude={"gate_mode"}),
                    data=data.summary(),
                    precision="torch.float32",
                    precision_scope="FP32",
                ),
            )
            self.assertEqual(
                [row["seconds"] for row in resumed["validation"]], [0.0, 2.0, 5.0]
            )
            self.assertEqual(
                [row["tokens"] for row in resumed["validation"]], [0, 2048, 4096]
            )
            self.assertEqual([row["step"] for row in resumed["training"]], [1, 2])
            self.assertEqual(
                [call.args for call in clock.call_args_list], [("cpu",)] * 8
            )
            self.assertEqual(resumed["cursor"], 16)
            self.assertEqual(resumed["step"], 2)
            for index, row in enumerate(resumed["training"]):
                self.assertEqual(
                    row["ids"], data.order[index * 8 : index * 8 + 8].tolist()
                )
                self.assertEqual(row["learning_rates"], [2e-5, 5e-4])
                self.assertGreater(row["gate_gradient"], 0)
                self.assertEqual(len(row["draw_checksum"]), 64)
            models = [tiny().eval(), tiny().eval()]
            for model, path in zip(models, (first, second)):
                record = restore(path, model)
                self.assertEqual(record["components"]["scheduler"]["last_epoch"], 2)
                self.assertEqual(
                    model.threshold, resumed["validation"][-1]["threshold"]
                )
                self.assertNotEqual(model.threshold, 0.5)
            for policy in ("one", "two", "learned"):
                predictions = [model(data.scoring, policy) for model in models]
                for field in ("scores", "decisions", "logits"):
                    torch.testing.assert_close(
                        *[getattr(item, field) for item in predictions], rtol=0, atol=0
                    )
            with self.assertRaises(ValueError):
                train_arm(Short(device="cpu", microbatch=1), data, "gated", first)

    def test_skipped_step_retries_identical_draws_without_scheduler_advance(self):
        # given
        model = tiny()
        config = ExperimentConfig(device="cpu")
        state = components(model, config)
        generator = torch.Generator().manual_seed(7)
        scaler = state["scaler"]
        masks = []
        handle = model.register_forward_hook(
            lambda module, args, result: masks.append(result.decisions)
        )
        # when
        with (
            patch.object(scaler, "get_scale", side_effect=[4, 2, 2, 2]),
            patch.object(scaler, "unscale_", wraps=scaler.unscale_) as unscale,
            patch(
                "torch.nn.utils.clip_grad_norm_", wraps=torch.nn.utils.clip_grad_norm_
            ) as clip,
            patch.object(
                scaler,
                "step",
                side_effect=lambda optimizer: (
                    optimizer.step() if len(masks) == 8 else None
                ),
            ),
        ):
            record = update(model, prepared().scoring, config, generator, **state)
        handle.remove()
        # then
        self.assertEqual(unscale.call_count, 2)
        unscale.assert_called_with(state["optimizer"])
        self.assertEqual(clip.call_args.args[1], 1.0)
        self.assertTrue(clip.call_args.kwargs["error_if_nonfinite"])
        self.assertEqual(record["retries"], 1)
        self.assertEqual(len(masks), 8)
        torch.testing.assert_close(masks[:4], masks[4:])
        self.assertEqual(state["scheduler"].last_epoch, 1)

    def test_accumulation_matches_average_of_explicit_microbatch_objectives(self):
        # given
        from looped_pythia.optimization import accumulate

        config = ExperimentConfig(device="cpu")
        batch = prepared().scoring
        model = tiny()
        expected = tiny()
        generator = torch.Generator().manual_seed(10)
        losses, penalties, draws, scores = [], [], [], []
        for inputs in batch.split(2):
            prediction = expected(inputs, "learned", labels=inputs, generator=generator)
            scores.append(prediction.scores)
            draws.append(prediction.decisions)
            losses.append(prediction.loss)
            penalties.append((prediction.scores.mean() - 0.5).square())
        loss, penalty_value = torch.stack(losses).mean(), torch.stack(penalties).mean()
        (loss + penalty_value).backward()
        # when
        record = accumulate(
            model,
            batch,
            config,
            generator.manual_seed(10),
            components(model, config)["scaler"],
        )
        # then
        self.assertEqual(record["penalty"], penalty_value.item())
        self.assertEqual(record["loss"], loss.item())
        self.assertEqual(record["repeat_rate"], torch.cat(draws).float().mean().item())
        self.assertEqual(record["mean_score"], torch.cat(scores).mean().item())
        self.assertEqual(
            record["score_std"], torch.cat(scores).std(correction=0).item()
        )
        for parameter, reference in zip(
            model.parameters(), expected.parameters(), strict=True
        ):
            torch.testing.assert_close(
                parameter.grad, reference.grad, atol=1e-8, rtol=1e-5
            )

    def test_wrong_backbone_rejected(self):
        # given
        config = ExperimentConfig(device="cpu")
        # when / then
        with (
            TemporaryDirectory() as output,
            patch("looped_pythia.train.load_model", side_effect=tiny),
            self.assertRaises(ValueError),
        ):
            train_arm(
                config, prepared(), "ordinary", Path(output) / "model.pt", "different"
            )

    def test_repeated_overflow_and_nonfinite_loss_fail_loudly(self):
        # given
        model = tiny()
        config = ExperimentConfig(device="cpu")
        state = components(model, config)
        generator = torch.Generator().manual_seed(7)
        scaler = state["scaler"]
        # when / then
        with (
            patch(
                "looped_pythia.optimization.accumulate",
                return_value={"loss": float("nan")},
            ),
            patch("torch.nn.utils.get_total_norm", return_value=torch.tensor(1.0)),
            patch.object(scaler, "step"),
            self.assertRaisesRegex(FloatingPointError, "Non-finite"),
        ):
            update(model, prepared().scoring, config, generator, **state)
        with (
            patch(
                "looped_pythia.optimization.accumulate", return_value={"loss": 0.0}
            ) as accumulate,
            patch("torch.nn.utils.get_total_norm", return_value=torch.tensor(1.0)),
            patch.object(scaler, "get_scale", side_effect=list(range(17, 0, -1))),
            patch.object(scaler, "step"),
            self.assertRaisesRegex(FloatingPointError, "Eight skipped"),
        ):
            update(model, prepared().scoring, config, generator, **state)
        self.assertEqual(accumulate.call_count, 8)

    def test_cuda_scaler_tracks_precision(self):
        # given
        model = tiny()
        config = ExperimentConfig(device="cuda")
        # when / then
        for dtype in (torch.float16, torch.bfloat16):
            with (
                patch(
                    "looped_pythia.optimization.precision", return_value=dtype
                ) as choose,
                patch("torch.amp.GradScaler") as scaler,
            ):
                components(model, config)
                choose.assert_called_once_with("cuda")
                scaler.assert_called_once_with("cuda", enabled=dtype == torch.float16)

    def test_resume_advances_full_warmup_at_the_same_step(self):
        # given
        class Warmup(Short):
            @property
            def steps(self):
                return 2

        config = Warmup(mode="full", device="cpu")
        data = prepared()
        data.mode = "full"

        def interrupt(path, model, state, generator, progress):
            save(path, model, state, generator, progress)
            if progress["step"] == 1:
                raise InterruptedError

        with (
            TemporaryDirectory() as directory,
            patch("looped_pythia.train.load_model", side_effect=tiny),
        ):
            path = Path(directory) / "gated.pt"
            # when
            with (
                patch("looped_pythia.train.save", side_effect=interrupt),
                self.assertRaises(InterruptedError),
            ):
                train_arm(config, data, "gated", path)
            resumed = train_arm(config, data, "gated", path)
            # then
            self.assertEqual(
                [row["learning_rates"] for row in resumed["training"]],
                [[peak * (step / 25) for peak in (2e-5, 5e-4)] for step in (1, 2)],
            )

    def test_seed_reset_precedes_model_initialization(self):
        # given
        import random
        import numpy as np

        observed = []

        def stop(policy):
            observed.append((random.random(), np.random.random(), torch.initial_seed()))
            raise InterruptedError

        config = ExperimentConfig(device="cpu")
        # when
        with patch("looped_pythia.train.load_model", side_effect=stop):
            for policy in ("ordinary", "fixed", "gated"):
                with self.assertRaises(InterruptedError):
                    train_arm(config, prepared(), policy, Path("unused.pt"))
        # then
        self.assertEqual(
            observed,
            [(random.Random(42).random(), np.random.RandomState(42).random(), 42)] * 3,
        )

    def test_unconstrained_gradients_equal_language_loss_alone(self):
        # given
        from looped_pythia.optimization import accumulate

        config = ExperimentConfig(device="cpu", gate_mode="unconstrained")
        batch = prepared().scoring
        model, reference = tiny(), tiny()
        generator = torch.Generator().manual_seed(44)
        loss = torch.stack(
            [
                reference(inputs, "learned", labels=inputs, generator=generator).loss
                for inputs in batch.split(config.microbatch)
            ]
        ).mean()
        loss.backward()
        # when
        with patch("looped_pythia.optimization.penalty") as budget:
            record = accumulate(
                model,
                batch,
                config,
                generator.manual_seed(44),
                components(model, config)["scaler"],
            )
        # then
        budget.assert_not_called()
        self.assertEqual(record["penalty"], 0)
        self.assertEqual(record["loss"], loss.item())
        self.assertGreater(model.gate.project.weight.grad.norm().item(), 0)
        for actual, expected in zip(
            model.parameters(), reference.parameters(), strict=True
        ):
            torch.testing.assert_close(actual.grad, expected.grad, atol=1e-8, rtol=1e-5)

    def test_budgeted_checkpoint_cannot_resume_as_unconstrained(self):
        # given
        with (
            TemporaryDirectory() as output,
            patch("looped_pythia.train.load_model", side_effect=tiny),
        ):
            config = ExperimentConfig(device="cpu")
            path = Path(output) / "model.pt"
            data = prepared()
            train_arm(config, data, "gated", path)
            # when / then
            with self.assertRaisesRegex(ValueError, "Incompatible checkpoint"):
                train_arm(
                    ExperimentConfig(device="cpu", gate_mode="unconstrained"),
                    data,
                    "gated",
                    path,
                )
