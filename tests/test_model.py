from unittest import TestCase

import torch
from torch.nn.functional import cross_entropy

from tests.fixtures import tiny


class TestModel(TestCase):
    def setUp(self):
        self.model = tiny().eval()
        self.inputs = torch.tensor([[2, 3, 5, 7, 9], [2, 4, 8, 2, 3]])

    def test_native_trace_and_parameter_identity_survive_switch_and_exception(self):
        # given
        backbone = self.model.backbone
        layers = backbone.gpt_neox.layers
        parameters = list(backbone.named_parameters())
        reference = backbone(self.inputs).logits
        calls = []
        handles = [
            layer.register_forward_hook(
                lambda module, args, output: calls.append(module)
            )
            for layer in layers
        ]
        # when
        for policy in ("one", "two", "one"):
            calls.clear()
            prediction = self.model(self.inputs, policy)
            # then
            if policy == "one":
                torch.testing.assert_close(
                    prediction.logits, reference, atol=1e-5, rtol=1e-5
                )
                self.assertEqual(calls, list(layers))
            else:
                self.assertEqual(
                    calls, [layers[index] for index in (0, 1, 2, 3, 2, 3, 4, 5)]
                )
        for handle in handles:
            handle.remove()
        with self.assertRaises(ValueError):
            self.model(self.inputs, "random")
        self.assertFalse(layers[4]._forward_pre_hooks)
        self.assertEqual(parameters, list(backbone.named_parameters()))
        self.assertEqual(len(layers), 6)
        for policy in ("learned", "random"):
            with self.assertRaises(ValueError):
                tiny("fixed")(self.inputs, policy)

    def test_packed_matches_dense_and_extremes_on_ragged_batches(self):
        # given
        masks = [
            torch.full_like(self.inputs, value, dtype=torch.bool)
            for value in (False, True)
        ]
        masks.extend(
            [
                torch.tensor([[0, 0, 1, 0, 0], [0, 0, 0, 0, 0]]),
                torch.tensor([[1, 0, 1, 0, 1], [0, 1, 0, 1, 0]]),
            ]
        )
        for index, mask in enumerate(masks):
            # when
            sizes = []
            handle = self.model.backbone.gpt_neox.layers[2].register_forward_hook(
                lambda module, args, outputs: sizes.append(args[0].shape[:2])
            )
            packed = self.model(self.inputs, "learned", forced=mask, packed=True)
            handle.remove()
            dense = self.model(self.inputs, "learned", forced=mask)
            # then
            self.assertEqual(
                sizes, [(2, 5)] + [(1, int(row.sum())) for row in mask if row.any()]
            )
            self.assertTrue(torch.isfinite(dense.logits).all())
            torch.testing.assert_close(
                packed.logits, dense.logits, rtol=1e-5, atol=1e-5
            )
            if index < 2:
                target = self.model(self.inputs, ("one", "two")[index])
                torch.testing.assert_close(
                    dense.logits, target.logits, rtol=1e-5, atol=1e-5
                )

    def test_future_and_labels_do_not_change_earlier_routes_or_logits(self):
        # given
        changed = self.inputs.clone()
        changed[:, 3:] += 1
        for packed in (True, False):
            # when
            before = self.model(
                self.inputs, "learned", labels=self.inputs, packed=packed
            )
            after = self.model(changed, "learned", packed=packed)
            relabeled = self.model(
                self.inputs, "learned", labels=changed, packed=packed
            )
            # then
            for field in ("scores", "decisions", "logits"):
                original = getattr(before, field)
                torch.testing.assert_close(
                    original[:, :3], getattr(after, field)[:, :3]
                )
                torch.testing.assert_close(original, getattr(relabeled, field))
            torch.testing.assert_close(before.decisions, before.scores >= 0.5)
            manual = cross_entropy(
                before.logits[:, :-1].reshape(-1, 32), self.inputs[:, 1:].flatten()
            )
            torch.testing.assert_close(before.loss, manual)

    def test_task_alone_updates_gate_and_both_shared_visits(self):
        # given
        model = self.model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0)
        initial = model.gate.project.weight.detach().clone()
        visits = []

        def capture(module, args, outputs):
            outputs[0].retain_grad()
            visits.append(outputs[0])

        handle = model.backbone.gpt_neox.layers[3].register_forward_hook(capture)
        # when
        prediction = model(
            self.inputs,
            "learned",
            labels=self.inputs,
            generator=torch.Generator().manual_seed(14),
        )
        prediction.loss.backward()
        optimizer.step()
        handle.remove()
        # then
        self.assertTrue(prediction.decisions.any() and not prediction.decisions.all())
        self.assertEqual(len(visits), 2)
        for value in [*visits, model.gate.project.weight]:
            self.assertTrue(value.grad.isfinite().all() and value.grad.norm() > 0)
        self.assertFalse(torch.equal(initial, model.gate.project.weight))
        self.assertTrue((visits[1].grad[~prediction.decisions] == 0).all())

    def test_seeded_masks_ties_and_empty_first_sequence(self):
        # given
        generator = torch.Generator().manual_seed(123)
        expected = torch.bernoulli(
            torch.full(self.inputs.shape, 0.6), generator=generator
        ).bool()
        model = self.model
        # when
        random = model(
            self.inputs, "random", generator=generator.manual_seed(123), random_rate=0.6
        )
        model.threshold = 0.5
        with torch.no_grad():
            model.gate.project.weight.zero_()
        learned = model(self.inputs, "learned")
        sampled = model.train()(
            self.inputs, "learned", generator=generator.manual_seed(20)
        )
        # then
        self.assertIsNone(random.scores)
        torch.testing.assert_close(random.decisions, expected)
        torch.testing.assert_close(
            sampled.decisions,
            torch.bernoulli(sampled.scores, generator=generator.manual_seed(20)).bool(),
        )
        self.assertTrue(learned.decisions.all())
        for options in [dict(packed=True), dict()]:
            with self.assertRaises(ValueError):
                model(self.inputs, "learned", **options)
        with self.assertRaises(ValueError):
            model(self.inputs, "random", random_rate=0.6)
        self.assertIs(model.backbone.config.use_cache, False)
        model.eval()
        mask = torch.tensor([[0] * 5, [0, 1, 1, 0, 1]])
        torch.testing.assert_close(
            model(self.inputs, "learned", forced=mask, packed=True).logits,
            model(self.inputs, "learned", forced=mask).logits,
        )

    def test_nested_call_rejected_and_hooks_cleaned(self):
        # given
        model = self.model
        handle = model.backbone.gpt_neox.layers[0].register_forward_hook(
            lambda *args: model(self.inputs, "two")
        )
        # when / then
        with self.assertRaises(ValueError):
            model(self.inputs, "two")
        handle.remove()
        self.assertFalse(model.backbone.gpt_neox.layers[4]._forward_pre_hooks)
        self.assertEqual(model(self.inputs, "one").logits.size(-1), 32)

    def test_backbone_must_have_exactly_six_layers(self):
        # given
        from looped_pythia.model import LoopedModel

        backbone = self.model.backbone
        del backbone.gpt_neox.layers[-1]
        # when / then
        with self.assertRaises(ValueError):
            LoopedModel(backbone, "fixed")
