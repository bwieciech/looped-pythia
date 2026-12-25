from unittest import TestCase
from unittest.mock import patch

import torch

from looped_pythia.probe import ExperimentConfig, inspect_checkpoint, probe
from tests.fixtures import Tokenizer, tiny


class TestProbe(TestCase):
    def test_inspection_traces_and_example(self):
        # given
        model = tiny("ordinary").eval()
        inputs = torch.tensor([[3, 6, 4, 3, 9]])
        expected = model(inputs, "one").logits[0, -1].log_softmax(-1)
        # when
        with (
            patch("looped_pythia.probe.load_model", return_value=model),
            patch("looped_pythia.probe.load_tokenizer", return_value=Tokenizer()),
        ):
            record = inspect_checkpoint(ExperimentConfig(device="cpu"))
        # then
        self.assertEqual(
            record["traces"], dict(one=list(range(6)), two=[0, 1, 2, 3, 2, 3, 4, 5])
        )
        self.assertEqual(record["gate_parameters"], 33)
        self.assertEqual(
            record["backbone_parameters"],
            sum(parameter.numel() for parameter in model.parameters()),
        )
        example = record["examples"]["one"]
        self.assertTrue(example["single_token"])
        self.assertAlmostEqual(example["log_is"], expected[2].item())
        self.assertAlmostEqual(example["log_are"], expected[3].item())
        self.assertAlmostEqual(
            example["ratio"], (expected[2] - expected[3]).exp().item(), places=6
        )

    def test_multitoken_and_random_control(self):
        # given
        class Split(Tokenizer):
            def encode(self, text, **kwargs):
                return (
                    [2, 3, 4]
                    if text.endswith(" is")
                    else [2, 3] if text.endswith(" are") else [2]
                )

        model = tiny().eval()
        expected = model(torch.tensor([[2, 3]]), "one").logits[0].log_softmax(-1)
        # when
        result = probe(model, Split(), "random", 101, 0.0)
        # then
        self.assertFalse(result["single_token"])
        self.assertAlmostEqual(
            result["log_is"], (expected[0, 3] + expected[1, 4]).item()
        )
        self.assertAlmostEqual(result["log_are"], expected[0, 3].item(), places=5)

    def test_strip_reflects_real_scores_and_decisions(self):
        # given
        model = tiny().eval()
        model.threshold = 0.51
        inputs = torch.tensor([[3, 6, 4, 3, 9]])
        expected = model(inputs, "learned")
        # when
        strip = probe(model, Tokenizer(), "learned")["strip"]
        # then
        self.assertEqual(
            strip,
            [
                dict(
                    position=i,
                    text=str(t),
                    score=score,
                    threshold=0.51,
                    repeat=score >= 0.51,
                )
                for i, (t, score) in enumerate(
                    zip(inputs[0].tolist(), expected.scores[0].tolist())
                )
            ],
        )

    def test_failed_inspection_cleans_post_hooks(self):
        # given
        model = tiny("ordinary").eval()
        layer = model.backbone.gpt_neox.layers[2]
        native = model.forward
        # when
        with (
            patch.object(
                model,
                "forward",
                side_effect=lambda inputs, policy: native(inputs, "one"),
            ),
            patch("looped_pythia.probe.load_model", return_value=model),
            patch("looped_pythia.probe.load_tokenizer", return_value=Tokenizer()),
            self.assertRaises(RuntimeError),
        ):
            inspect_checkpoint(ExperimentConfig(device="cpu"))
        # then
        self.assertFalse(layer._forward_hooks)

    def test_prompt_boundary_change_is_not_silently_misscored(self):
        # given
        tokenizer = Tokenizer()
        # when / then
        with (
            patch.object(tokenizer, "encode", side_effect=[[3], [7, 2]]),
            self.assertRaises(ValueError),
        ):
            probe(tiny().eval(), tokenizer, "one")
