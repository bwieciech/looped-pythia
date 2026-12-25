import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from looped_pythia.checkpoint import backbone_checksum, restore, restore_random, save
from looped_pythia.config import BATCH_SIZE, BLOCK_SIZE, ExperimentConfig, TrainPolicy
from looped_pythia.data import PreparedData
from looped_pythia.evaluate import validate
from looped_pythia.model import load_model
from looped_pythia.optimization import components, update
from looped_pythia.precision import precision_scope
from looped_pythia.runtime import configure_precision, precision, timestamp


def train_arm(
    config: ExperimentConfig,
    data: PreparedData,
    train_policy: TrainPolicy,
    path: Path,
    expected_checksum: Optional[str] = None,
) -> dict:
    data.check(config)
    identity = dict(
        policy=train_policy,
        config=config.run_config(),
        data=data.summary(),
        precision=str(precision(config.device)),
        precision_scope=precision_scope(config.device),
    )
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    generator = torch.Generator(device=config.device).manual_seed(config.gate_seed)
    model = load_model(train_policy)
    initial = backbone_checksum(model)
    if expected_checksum is not None and initial != expected_checksum:
        raise ValueError("Initial backbone differs between training runs")
    model.to(config.device).train()
    configure_precision(model, config.device)
    state = components(model, config)
    progress = dict(
        identity=identity,
        initial=initial,
        step=0,
        cursor=0,
        seconds=0.0,
        validation=[],
        training=[],
    )
    if path.exists():
        record = restore(path, model)
        progress = record["progress"]
        if (
            progress["identity"] != identity
            or progress["initial"] != initial
            or progress["cursor"] != progress["step"] * BATCH_SIZE
        ):
            raise ValueError("Incompatible checkpoint")
        for key, component in state.items():
            component.load_state_dict(record["components"][key])
        restore_random(record["random"], generator)
        del record
    for boundary in config.validation_steps:
        if progress["validation"] and boundary <= progress["step"]:
            continue
        train_interval(model, config, data, progress, boundary, generator, state)
        progress["validation"].append(
            dict(
                step=boundary,
                tokens=boundary * BATCH_SIZE * BLOCK_SIZE,
                seconds=progress["seconds"],
                **validate(model, data, config),
            )
        )
        save(path, model, state, generator, progress)
    return progress


def train_interval(
    model,
    config: ExperimentConfig,
    data: PreparedData,
    progress: dict,
    boundary: int,
    generator: torch.Generator,
    state: dict,
) -> None:
    if boundary == 0:
        return
    start = timestamp(config.device)
    for step in range(progress["step"] + 1, boundary + 1):
        cursor = progress["cursor"]
        indices = data.order[cursor : cursor + BATCH_SIZE]
        batch = data.train.blocks[indices].to(config.device)
        record = update(model, batch, config, generator, **state)
        progress["training"].append(dict(step=step, ids=indices.tolist(), **record))
        progress.update(step=step, cursor=cursor + BATCH_SIZE)
    progress["seconds"] += timestamp(config.device) - start
