import math
from unittest import TestCase
from unittest.mock import patch

import torch

from looped_pythia.config import ExperimentConfig
from looped_pythia.evaluate import score, validate
from looped_pythia.runtime import benchmark
from tests.fixtures import tiny, prepared


class TestEvaluation(TestCase):
    def test_unequal_batches_weight_targets_and_include_last_input_in_rate(self):
        # given
        model = tiny().eval()
        blocks = prepared().scoring[:3]
        inputs = blocks.numel()
        expected = model(blocks, "learned", labels=blocks)
        # when
        result = score(model, blocks, ExperimentConfig(device="cpu"), "learned")
        # then
        loss = expected.loss.item()
        self.assertAlmostEqual(result["loss"], loss, places=5)
        self.assertAlmostEqual(result["nll"], loss * 15, places=4)
        self.assertAlmostEqual(result["perplexity"], math.exp(loss), places=4)
        self.assertEqual(result["targets"], 15)
        self.assertEqual(result["inputs"], 18)
        rate = expected.decisions.sum().item() / inputs
        self.assertEqual(result["repeat_rate"], rate)
        self.assertEqual(result["depth"], 6 + 2 * rate)

    def test_validation_uses_only_calibration_slice_and_restores_training(self):
        # given
        model = tiny()
        data = prepared()
        config = ExperimentConfig(device="cpu")
        expected = model.eval()(data.calibration, "learned").scores.quantile(0.5).item()
        # when
        result = validate(model.train(), data, config)
        # then
        self.assertTrue(model.training)
        self.assertEqual(result["threshold"], expected)
        self.assertEqual(result["calibration"]["threshold"], expected)
        self.assertEqual(result["inputs"], 48)
        self.assertEqual(result["targets"], 40)
        self.assertEqual(result["eval_policy"], "learned")
        self.assertEqual(result["train_policy"], "gated")

    def test_benchmark_excludes_warmup_and_loss(self):
        # given
        config = ExperimentConfig(device="cpu")
        inputs = prepared().scoring
        times = [t for i in range(40) for t in (i * 20, i * 20 + (10 if i < 10 else 2))]
        # when
        with (
            patch("looped_pythia.runtime.timestamp", side_effect=times),
            patch("torch.nn.Module.forward") as forward,
        ):
            result = benchmark(torch.nn.Module(), inputs, config, "learned", None, None)
        # then
        self.assertEqual(forward.call_count, 40)
        self.assertTrue(forward.call_args.kwargs["packed"])
        self.assertNotIn("labels", forward.call_args.kwargs)
        torch.testing.assert_close(forward.call_args.args[0], inputs[:2])
        self.assertEqual(
            result,
            dict(
                execution="packed",
                seconds=[2] * 30,
                tokens_per_second=6.0,
                peak_bytes=None,
            ),
        )

    def test_precision_requires_native_bfloat16(self):
        # given
        from looped_pythia.runtime import precision

        with patch(
            "torch.cuda.is_bf16_supported", side_effect=[False, True]
        ) as supported:
            # when
            choices = [precision("cuda"), precision("cuda"), precision("cpu")]
            # then
            self.assertEqual(choices, [torch.float16, torch.bfloat16, torch.float32])
            supported.assert_called_with(including_emulation=False)

    def test_mixed_feed_forward_layers_return_fp32_logits(self):
        # given
        from looped_pythia.runtime import configure_precision

        model = tiny().eval()
        outputs = []
        handles = [
            module.register_forward_hook(
                lambda module, args, result: outputs.append(result.dtype)
            )
            for module in [layer.mlp for layer in model.backbone.gpt_neox.layers]
            + [model.backbone.embed_out]
        ]
        # when
        with patch(
            "looped_pythia.runtime.precision", return_value=torch.float16
        ) as choose:
            configure_precision(model, "cpu")
        model(prepared().scoring, "one")
        for handle in handles:
            handle.remove()
        # then
        choose.assert_called_once_with("cpu")
        self.assertEqual(outputs, [torch.float16] * 6 + [torch.float32])

    def test_cuda_benchmark_synchronizes_and_resets_peak_after_warmup(self):
        # given
        from unittest.mock import Mock

        config = ExperimentConfig(device="cuda")
        inputs = Mock()
        inputs.numel.return_value = 512
        blocks = Mock()
        blocks.__getitem__ = Mock(return_value=inputs)
        inputs.to.return_value = inputs
        model = Mock()
        # when
        with (
            patch("torch.cuda.synchronize") as synchronize,
            patch(
                "torch.cuda.reset_peak_memory_stats",
                side_effect=lambda: self.assertEqual(model.call_count, 10),
            ) as reset,
            patch("torch.cuda.max_memory_allocated", return_value=117),
        ):
            result = benchmark(model, blocks, config, "one", None, None)
        # then
        reset.assert_called_once()
        synchronize.assert_called()
        self.assertEqual(result["peak_bytes"], 117)
        self.assertEqual(result["execution"], "dense")

    def test_unconstrained_validation_skips_calibration_and_permits_no_repeats(self):
        # given
        model = tiny().train()
        model.threshold = 0.1
        with torch.no_grad():
            model.gate.project.weight.zero_()
            model.gate.project.bias.fill_(-0.2)
        config = ExperimentConfig(device="cpu", gate_mode="unconstrained")
        data = prepared()
        # when
        with patch("looped_pythia.evaluate.calibrate") as calibration:
            result = validate(model, data, config)
        # then
        calibration.assert_not_called()
        self.assertTrue(model.training)
        self.assertEqual(result["threshold"], 0.5)
        self.assertEqual(result["calibration"], {})
        self.assertEqual(result["repeat_rate"], 0.0)
        self.assertEqual(result["targets"], 40)
        self.assertEqual(
            result["loss"], score(model.eval(), data.scoring, config, "one")["loss"]
        )
