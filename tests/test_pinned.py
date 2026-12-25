import os
from unittest import TestCase, skipUnless

import torch

from looped_pythia.model import load_model, load_tokenizer
from looped_pythia.probe import PROMPT


@skipUnless(os.getenv("LOOPED_REAL"), "Requires pinned Pythia")
class TestPinned(TestCase):
    @torch.inference_mode()
    def test_real_mixed_routes_match_dense_on_prompt_blocks(self):
        # given
        model = load_model("gated").eval()
        tokens = load_tokenizer().encode((PROMPT + " ") * 80, add_special_tokens=False)[
            :256
        ]
        inputs = torch.tensor([tokens, tokens])
        mask = torch.rand(2, 256, generator=torch.Generator().manual_seed(42)) > 0.5
        # when
        dense = model(inputs, "learned", labels=inputs, forced=mask)
        packed = model(inputs, "learned", labels=inputs, forced=mask, packed=True)
        # then
        torch.testing.assert_close(packed.logits, dense.logits, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(packed.loss, dense.loss, atol=1e-4, rtol=0)

    @torch.inference_mode()
    def test_mixed_losses_and_distributions_track_fp32_at_both_depths_and_with_routing(
        self,
    ):
        # given
        from looped_pythia.data import read_split
        from looped_pythia.precision import set_compute_dtype

        inputs = read_split("validation", load_tokenizer()).blocks[32:34]
        mask = (
            torch.rand(inputs.shape, generator=torch.Generator().manual_seed(42)) > 0.5
        )
        baseline = load_model("gated").eval()
        for dtype in (torch.float16, torch.bfloat16):
            model = load_model("gated").eval()
            model.load_state_dict(baseline.state_dict())
            set_compute_dtype(model, dtype)
            for policy in ("one", "two", "learned"):
                with self.subTest(dtype=dtype, policy=policy):
                    expected = baseline(inputs, policy, labels=inputs, forced=mask)
                    # when
                    with torch.autocast("cpu", dtype):
                        mixed = model(
                            inputs, policy, labels=inputs, forced=mask, packed=True
                        )
                    # then
                    self.assertEqual(mixed.logits.dtype, torch.float32)
                    self.assertTrue(mixed.logits.isfinite().all())
                    torch.testing.assert_close(
                        mixed.loss, expected.loss, rtol=0, atol=0.01
                    )
                    divergence = (
                        torch.nn.functional.kl_div(
                            mixed.logits.log_softmax(-1),
                            expected.logits.log_softmax(-1),
                            log_target=True,
                            reduction="sum",
                        )
                        / inputs.numel()
                    )
                    self.assertLess(divergence.item(), 0.002)
