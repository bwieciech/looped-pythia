import hashlib
from typing import Dict

import numpy as np
import pyarrow.parquet as parquet
import torch
from huggingface_hub import hf_hub_download
from tensordict import tensorclass
from torch import Tensor
from transformers import PreTrainedTokenizerBase

from looped_pythia.config import (
    BATCH_SIZE,
    BLOCK_SIZE,
    DATA_REVISION,
    DATASET,
    SUBSET,
    ExperimentConfig,
)
from looped_pythia.model import load_tokenizer


def checksum(tensor: Tensor) -> str:
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


@tensorclass
class Split:
    blocks: Tensor
    tokens: int

    def summary(self) -> dict:
        return dict(
            tokens=int(self.tokens),
            blocks=len(self.blocks),
            discarded=int(self.tokens) % BLOCK_SIZE,
            checksum=checksum(self.blocks),
        )


@tensorclass
class PreparedData:
    train: Split
    validation: Split
    order: Tensor
    calibration: Tensor
    scoring: Tensor
    seed: int
    mode: str

    def check(self, config: ExperimentConfig) -> None:
        if (
            int(self.seed) != config.seed
            or self.mode != config.mode
            or len(self.order) != config.steps * BATCH_SIZE
        ):
            raise ValueError("Prepare data again for this profile and seed")

    def summary(self) -> Dict[str, dict]:
        return dict(
            train=self.train.summary(),
            validation=self.validation.summary(),
            selected=dict(
                blocks=len(self.order),
                checksum=checksum(self.order),
                calibration=len(self.calibration),
                scoring=len(self.scoring),
            ),
        )


def read_split(name: str, tokenizer: PreTrainedTokenizerBase) -> Split:
    path = hf_hub_download(
        DATASET,
        f"{SUBSET}/{name}-00000-of-00001.parquet",
        revision=DATA_REVISION,
        repo_type="dataset",
    )
    rows = parquet.read_table(path, columns=["text"])["text"].to_pylist()
    tokens = tokenizer.encode(
        "\n\n".join(rows), add_special_tokens=False, truncation=False, verbose=False
    )
    complete = len(tokens) // BLOCK_SIZE * BLOCK_SIZE
    blocks = torch.tensor(tokens[:complete], dtype=torch.long).reshape(-1, BLOCK_SIZE)
    return Split(blocks, len(tokens), batch_size=[])


def prepare_data(config: ExperimentConfig) -> PreparedData:
    tokenizer = load_tokenizer()
    train = read_split("train", tokenizer)
    validation = read_split("validation", tokenizer)
    count = config.steps * BATCH_SIZE
    order = np.random.default_rng(config.seed).permutation(len(train.blocks))[:count]
    boundary = config.calibration_blocks
    end = boundary + 8 if config.mode == "smoke" else len(validation.blocks)
    if len(order) != count or len(validation.blocks) < end or end <= boundary:
        raise ValueError("Insufficient complete blocks")
    return PreparedData(
        train,
        validation,
        torch.from_numpy(order),
        validation.blocks[:boundary],
        validation.blocks[boundary:end],
        config.seed,
        config.mode,
        batch_size=[],
    )
