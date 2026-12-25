from unittest import TestCase
from unittest.mock import patch, Mock

import numpy as np
import pyarrow as arrow
import torch

from looped_pythia.config import ExperimentConfig, DATA_REVISION, DATASET
from looped_pythia.data import prepare_data, read_split, Split


class TestData(TestCase):
    def test_exact_row_join_pin_and_tail(self):
        # given
        tokenizer = Mock()
        tokenizer.encode.return_value = list(range(514))
        rows = arrow.table(dict(text=["a", "", "b", ""]))
        # when
        with (
            patch("looped_pythia.data.hf_hub_download") as download,
            patch("looped_pythia.data.parquet.read_table", return_value=rows) as read,
        ):
            split = read_split("validation", tokenizer)
        # then
        read.assert_called_once_with(download.return_value, columns=["text"])
        download.assert_called_once_with(
            DATASET,
            "wikitext-2-raw-v1/validation-00000-of-00001.parquet",
            revision=DATA_REVISION,
            repo_type="dataset",
        )
        tokenizer.encode.assert_called_once_with(
            "a\n\n\n\nb\n\n", add_special_tokens=False, truncation=False, verbose=False
        )
        torch.testing.assert_close(split.blocks, torch.arange(512).reshape(2, 256))
        self.assertEqual(split.summary()["discarded"], 2)
        self.assertEqual(split.summary()["tokens"], 514)
        self.assertEqual(split.summary()["blocks"], 2)

    def test_profiles_order_and_disjoint_slices(self):
        # given
        train = Split(torch.arange(5000)[:, None], 5000, batch_size=[])
        validation = Split(torch.arange(45)[:, None], 45, batch_size=[])
        for mode, count, boundary, end in [
            ("smoke", 16, 4, 12),
            ("full", 4000, 32, 45),
        ]:
            config = ExperimentConfig(mode=mode)
            # when
            with (
                patch("looped_pythia.data.load_tokenizer") as loader,
                patch(
                    "looped_pythia.data.read_split", side_effect=[train, validation]
                ) as reader,
            ):
                data = prepare_data(config)
            # then
            data.check(config)
            self.assertEqual(
                [call.args for call in reader.call_args_list],
                [("train", loader.return_value), ("validation", loader.return_value)],
            )
            torch.testing.assert_close(
                data.order,
                torch.from_numpy(np.random.default_rng(42).permutation(5000)[:count]),
            )
            torch.testing.assert_close(data.calibration, validation.blocks[:boundary])
            torch.testing.assert_close(data.scoring, validation.blocks[boundary:end])
            self.assertEqual(data.summary()["selected"]["blocks"], count)
            with self.assertRaises(ValueError):
                data.check(ExperimentConfig(mode=mode, seed=5))

    def test_insufficient_blocks_rejected(self):
        # given
        for mode, train_count, validation_count in [
            ("smoke", 15, 12),
            ("smoke", 16, 11),
            ("full", 4000, 32),
        ]:
            train = Split(torch.empty(train_count, 1), train_count, batch_size=[])
            validation = Split(
                torch.empty(validation_count, 1), validation_count, batch_size=[]
            )
            # when / then
            with (
                patch("looped_pythia.data.load_tokenizer"),
                patch("looped_pythia.data.read_split", side_effect=[train, validation]),
                self.assertRaises(ValueError),
            ):
                prepare_data(ExperimentConfig(mode=mode))
