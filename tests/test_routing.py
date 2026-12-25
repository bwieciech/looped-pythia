from unittest import TestCase

import torch

from looped_pythia.routing import (
    RepeatGate,
    active_mask,
    calibrate,
    sample,
    select,
    statistics,
)


class TestRouting(TestCase):
    def test_mask_is_self_only_for_inactive_queries_and_causal_for_active(self):
        # given
        active = torch.tensor([[False, True, False, True]])
        # when
        mask = active_mask(active, torch.float32)
        # then
        expected = torch.eye(4, dtype=torch.bool)
        expected[3, 1] = True
        torch.testing.assert_close(mask == 0, expected[None, None])
        self.assertTrue((mask[mask != 0] == torch.finfo(torch.float32).min).all())

    def test_gate_projects_normalized_features_in_fp32(self):
        # given
        torch.manual_seed(8)
        gate = RepeatGate()
        inputs = torch.randn(2, 5, 512).bfloat16()
        normalized = torch.nn.functional.layer_norm(inputs.float(), (512,))
        # when
        with torch.autocast("cpu", dtype=torch.bfloat16):
            scores = gate(inputs)
        # then
        self.assertEqual(sum(parameter.numel() for parameter in gate.parameters()), 513)
        self.assertAlmostEqual(gate.project.weight.std().item(), 0.01, delta=0.001)
        self.assertEqual(gate.project.bias.item(), 0)
        torch.testing.assert_close(
            scores, (normalized @ gate.project.weight.T).squeeze(-1).sigmoid()
        )

    def test_binary_forward_and_probability_gradient(self):
        # given
        scores = torch.tensor([0.3, 0.9], requires_grad=True)
        first = torch.tensor([[1.0], [2.0]])
        second = torch.tensor([[3.0], [7.0]])
        # when
        output = select(first, second, torch.tensor([False, True]), scores)
        output.sum().backward()
        # then
        torch.testing.assert_close(output, torch.tensor([[1.0], [7.0]]), rtol=0, atol=0)
        torch.testing.assert_close(scores.grad, torch.tensor([2.0, 5.0]))

    def test_median_ties_collapse_and_generator(self):
        # given
        scores = torch.tensor([0.0, 0.4, 0.6, 1.0])
        generator = torch.Generator().manual_seed(7)
        # when
        decisions = sample(scores, generator)
        summary = statistics(scores, 0.4)
        # then
        self.assertEqual(calibrate(scores), 0.5)
        self.assertEqual(summary["ties"], 1)
        self.assertEqual(summary["saturation_fraction"], 0.5)
        self.assertEqual(summary["uncalibrated_rate"], 0.5)
        self.assertFalse(summary["collapsed"])
        self.assertTrue(statistics(torch.ones(4), 1.0)["collapsed"])
        torch.testing.assert_close(
            decisions,
            torch.bernoulli(scores, generator=generator.manual_seed(7)).bool(),
        )

    def test_diagnostics_report_population_statistics_and_inclusive_cutoffs(self):
        # given
        scores = torch.tensor([0.01, 0.49, 0.5, 0.99])
        # when
        result = statistics(scores, 0.49)
        # then
        self.assertEqual(
            result,
            dict(
                threshold=0.49,
                min_score=scores.min().item(),
                max_score=scores.max().item(),
                mean_score=scores.mean().item(),
                score_std=scores.std(correction=0).item(),
                ties=1,
                uncalibrated_rate=0.5,
                saturation_fraction=0.5,
                collapsed=False,
            ),
        )
