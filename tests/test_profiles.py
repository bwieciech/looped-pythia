from unittest import TestCase
from unittest.mock import patch

import torch

from looped_pythia.config import DATA_REVISION, ExperimentConfig, MODEL, MODEL_REVISION
from looped_pythia.experiment import settings
from looped_pythia.model import load_model, load_tokenizer
from tests.fixtures import tiny


class TestProfiles(TestCase):
    def test_model_and_tokenizer_share_pin_and_use_eager_fp32(self):
        # given
        backbone = tiny().backbone
        with (
            patch(
                "looped_pythia.model.GPTNeoXForCausalLM.from_pretrained",
                return_value=backbone,
            ) as loader,
            patch("looped_pythia.model.AutoTokenizer.from_pretrained") as tokenizer,
        ):
            # when
            model = load_model("gated")
            load_tokenizer()
            # then
            self.assertIs(model.backbone, backbone)
            self.assertIsNotNone(model.gate)
            loader.assert_called_once_with(
                MODEL,
                revision=MODEL_REVISION,
                dtype=torch.float32,
                attn_implementation="eager",
            )
            tokenizer.assert_called_once_with(MODEL, revision=MODEL_REVISION)

    def test_profiles_define_separate_calibration_and_validation_schedules(self):
        # given
        smoke = ExperimentConfig()
        full = ExperimentConfig(mode="full")
        # when
        schedules = [
            (config.steps, config.calibration_blocks, config.validation_steps)
            for config in (smoke, full)
        ]
        # then
        self.assertEqual(
            schedules, [(2, 4, (0, 2)), (500, 32, (0, 100, 200, 300, 400, 500))]
        )

    def test_manifest_identifies_the_actual_experiment(self):
        # given
        config = ExperimentConfig(mode="full", device="cuda")
        # when
        with (
            patch("torch.cuda.get_device_name", return_value="GPU"),
            patch("torch.cuda.is_bf16_supported", return_value=False),
        ):
            actual = settings(config)
        # then
        self.assertEqual(actual["model_revision"], MODEL_REVISION)
        self.assertEqual(actual["data_revision"], DATA_REVISION)
        self.assertEqual(actual["subset"], "wikitext-2-raw-v1")
        self.assertEqual(actual["random_seeds"], [101, 102, 103])
        self.assertEqual(actual["budget"], 0.5)
        self.assertEqual(actual["penalty_weight"], 1.0)
        self.assertEqual(actual["warmup"], 25)
        self.assertEqual(actual["precision"], "torch.float16")

    def test_unconstrained_settings_are_distinct_and_replayable(self):
        # given
        original = ExperimentConfig(mode="full", device="cpu")
        free = ExperimentConfig(mode="full", device="cpu", gate_mode="unconstrained")
        # when
        previous = settings(original)
        current = settings(free)
        # then
        self.assertNotIn("gate_mode", previous["config"])
        self.assertEqual(current["config"], free.model_dump())
        self.assertEqual(ExperimentConfig(**current["config"]), free)
        self.assertEqual(ExperimentConfig(**previous["config"]), original)
        self.assertEqual(current["penalty_weight"], 0.0)
        self.assertIsNone(current["budget"])
        self.assertEqual(free.calibration_blocks, original.calibration_blocks)
        self.assertEqual(free.validation_steps, original.validation_steps)
