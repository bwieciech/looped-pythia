import random
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from looped_pythia.checkpoint import random_states, restore_random, backbone_checksum
from tests.fixtures import tiny


class TestCheckpoint(TestCase):
    def test_exact_rng_restoration_with_cuda_state(self):
        # given
        generator = torch.Generator().manual_seed(7)

        def draws():
            return (
                random.random(),
                np.random.random(),
                torch.rand(5),
                torch.rand(5, generator=generator),
            )

        state = random_states(generator)
        expected = draws()
        state["cuda"] = [torch.tensor([1, 2])]
        # when
        with patch("torch.cuda.set_rng_state_all") as reset:
            restore_random(state, generator)
        # then
        reset.assert_called_once_with(state["cuda"])
        torch.testing.assert_close(draws(), expected, rtol=0, atol=0)

    def test_checksum_excludes_gate_but_detects_last_backbone_parameter(self):
        # given
        model = tiny()
        expected = backbone_checksum(model)
        # when
        with torch.no_grad():
            model.gate.project.bias.add_(1)
            unchanged = backbone_checksum(model)
            list(model.backbone.parameters())[-1].add_(1)
        # then
        self.assertEqual(unchanged, expected)
        self.assertNotEqual(backbone_checksum(model), expected)

    def test_cuda_generator_saves_cuda_states(self):
        # given
        from unittest.mock import Mock

        generator = Mock()
        generator.device.type = "cuda"
        # when
        with patch(
            "torch.cuda.get_rng_state_all", return_value=[torch.tensor([5])]
        ) as capture:
            states = random_states(generator)
        # then
        capture.assert_called_once_with()
        torch.testing.assert_close(states["cuda"], [torch.tensor([5])])

    def test_round_trip_matches_pre_save_forced_and_learned_logits(self):
        # given
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from looped_pythia.checkpoint import save, restore

        original = tiny().eval()
        original.threshold = 0.48
        with torch.no_grad():
            original.gate.project.bias.add_(0.01)
            original.backbone.embed_out.weight.mul_(2)
        inputs = torch.tensor([[3, 4, 8, 2, 6]])
        before = [
            original(inputs, policy, packed=True)
            for policy in ("one", "two", "learned")
        ]
        # when
        with TemporaryDirectory() as output:
            path = Path(output) / "model.pt"
            save(path, original, {}, torch.Generator(), {})
            reloaded = tiny().eval()
            restore(path, reloaded)
        # then
        self.assertEqual(reloaded.threshold, 0.48)
        for policy, expected in zip(("one", "two", "learned"), before):
            after = reloaded(inputs, policy, packed=True)
            for field in ("scores", "decisions", "logits"):
                torch.testing.assert_close(
                    getattr(after, field), getattr(expected, field), rtol=0, atol=0
                )
