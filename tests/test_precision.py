from unittest import TestCase

import torch
from torch.nn import functional

from looped_pythia.precision import (
    attention_output,
    centered_projection,
    set_compute_dtype,
)
from tests.fixtures import tiny, prepared


class TestPrecision(TestCase):
    def test_large_common_logit_preserves_small_differences_and_gradients(self):
        # given
        for dtype in (torch.float16, torch.bfloat16):
            hidden = torch.tensor([[1.0, 2.0], [1.0, -1.0]], requires_grad=True)
            weight = torch.tensor(
                [[1024.0, -0.125], [1024.0, 0.125]], requires_grad=True
            )
            reference = functional.linear(hidden, weight)
            targets = torch.tensor([1, 0])
            expected = torch.autograd.grad(
                functional.cross_entropy(reference, targets), (hidden, weight)
            )
            # when
            logits = centered_projection(weight, dtype, hidden)
            gradients = torch.autograd.grad(
                functional.cross_entropy(logits, targets), (hidden, weight)
            )
            # then
            self.assertEqual(logits.dtype, torch.float32)
            torch.testing.assert_close(logits, reference, rtol=0, atol=0)
            torch.testing.assert_close(gradients, expected, rtol=0.005, atol=1e-4)

    def test_reduced_precision_products_restore_offset_and_bias_in_fp32_output(self):
        # given
        torch.manual_seed(17)
        hidden = torch.randn(3, 5, 8)
        weight = torch.randn(12, 8)
        bias = torch.randn(12)
        mean = weight.mean(0)
        for dtype in (torch.float16, torch.bfloat16):
            # when
            logits = centered_projection(weight, dtype, hidden)
            output = attention_output(weight, bias, dtype, hidden)
            # then
            residual = functional.linear(hidden.to(dtype), (weight - mean).to(dtype))
            expected = functional.linear(
                hidden.to(dtype), weight.to(dtype), bias.to(dtype)
            )
            torch.testing.assert_close(output, expected.float(), atol=0, rtol=0)
            torch.testing.assert_close(
                logits, (hidden @ mean).unsqueeze(-1) + residual, atol=1e-6, rtol=0
            )

    def test_ambient_autocast_cannot_overflow_attention_and_shared_weights_keep_gradients(
        self,
    ):
        # given
        inputs = prepared().scoring[:2]
        forced = inputs % 2 == 0
        for dtype in (torch.float16, torch.bfloat16):
            model = tiny()
            layers = model.backbone.gpt_neox.layers
            with torch.no_grad():
                layers[3].attention.query_key_value.bias.reshape(2, 3, 16)[
                    :, :2, 8:
                ].fill_(300.0)
            parameters = list(model.named_parameters())
            set_compute_dtype(model, dtype)
            projections = []
            handle = layers[3].attention.query_key_value.register_forward_hook(
                lambda module, args, result: projections.append(result.dtype)
            )
            # when
            with torch.autocast("cpu", dtype):
                result = model(inputs, "learned", labels=inputs, forced=forced)
            result.loss.backward()
            handle.remove()
            # then
            self.assertEqual(projections, [torch.float32, torch.float32])
            self.assertEqual(parameters, list(model.named_parameters()))
            self.assertEqual(result.scores.dtype, torch.float32)
            self.assertTrue(torch.isfinite(result.loss))
            for parameter in (
                model.gate.project.weight,
                model.backbone.embed_out.weight,
                layers[3].attention.dense.weight,
                layers[3].attention.query_key_value.weight,
            ):
                self.assertTrue(parameter.grad.isfinite().all())
                self.assertGreater(parameter.grad.norm().item(), 0)
            restored = tiny()
            restored.load_state_dict(model.state_dict())
            set_compute_dtype(restored, dtype)
            after = restored.eval()(inputs, "learned", forced=forced)
            torch.testing.assert_close(after.logits, result.logits, atol=0, rtol=0)
            packed = restored(inputs, "learned", forced=forced, packed=True)
            torch.testing.assert_close(packed.logits, after.logits, atol=0.002, rtol=0)

    def test_outer_autocast_does_not_cache_detached_weights_across_passes(self):
        # given
        model = tiny()
        inputs = prepared().scoring[:2]
        set_compute_dtype(model, torch.bfloat16)
        # when
        with torch.autocast("cpu", torch.bfloat16):
            with torch.no_grad():
                model(inputs, "two")
            result = model(inputs, "two", labels=inputs)
        result.loss.backward()
        # then
        for parameter in model.backbone.parameters():
            self.assertIsNotNone(parameter.grad)

    def test_reconfiguring_precision_restores_native_projections(self):
        # given
        model = tiny().eval()
        inputs = prepared().scoring
        expected = model(inputs, "two").logits
        outputs = []
        handle = model.backbone.gpt_neox.layers[2].mlp.register_forward_hook(
            lambda module, args, result: outputs.append(result.dtype)
        )
        # when
        for dtype in (torch.float16, torch.bfloat16, torch.bfloat16, torch.float32):
            set_compute_dtype(model, dtype)
            self.assertEqual(model.compute_dtype, dtype)
            model(inputs, "one")
        handle.remove()
        # then
        self.assertEqual(
            outputs, [torch.float16, torch.bfloat16, torch.bfloat16, torch.float32]
        )
        torch.testing.assert_close(
            model(inputs, "two").logits, expected, rtol=0, atol=0
        )
