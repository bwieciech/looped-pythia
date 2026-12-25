import math
from typing import Optional

import torch
from torch import Tensor

from looped_pythia.config import POLICIES, EvalPolicy, ExperimentConfig
from looped_pythia.data import PreparedData
from looped_pythia.model import LoopedModel
from looped_pythia.routing import calibrate, statistics


def metrics(nll: float, targets: int, inputs: int, repeats: int) -> dict:
    loss = nll / targets
    rate = repeats / inputs
    return dict(
        loss=loss,
        perplexity=math.exp(loss),
        nll=nll,
        targets=targets,
        inputs=inputs,
        repeat_rate=rate,
        depth=6 + 2 * rate,
    )


@torch.inference_mode()
def score(
    model: LoopedModel,
    blocks: Tensor,
    config: ExperimentConfig,
    eval_policy: EvalPolicy,
    seed: Optional[int] = None,
    rate: Optional[float] = None,
    calibration: bool = False,
) -> dict:
    device = config.device
    generator = (
        None if seed is None else torch.Generator(device=device).manual_seed(seed)
    )
    nll, targets, repeats = 0.0, 0, 0
    scores = []
    for batch in blocks.split(config.microbatch):
        inputs = batch.to(device)
        result = model(
            inputs,
            eval_policy,
            labels=inputs,
            packed=True,
            generator=generator,
            random_rate=rate,
        )
        count = inputs.size(0) * (inputs.size(1) - 1)
        nll += result.loss.item() * count
        targets += count
        if result.scores is not None:
            scores.append(result.scores.cpu())
        if result.decisions is not None:
            repeats += result.decisions.sum().item()
        elif eval_policy == "two":
            repeats += inputs.numel()
        del result
    if calibration:
        values = torch.cat(scores)
        model.threshold = calibrate(values)
        return statistics(values, model.threshold)
    record = metrics(nll, targets, blocks.numel(), repeats)
    if scores:
        record.update(statistics(torch.cat(scores), model.threshold))
    return record


def validate(model: LoopedModel, data: PreparedData, config: ExperimentConfig) -> dict:
    training = model.training
    model.eval()
    policy = next(iter(POLICIES[model.train_policy]))
    try:
        calibration = {}
        if policy == "learned" and config.gate_mode == "unconstrained":
            model.threshold = 0.5
        elif policy == "learned":
            calibration = score(
                model, data.calibration, config, policy, calibration=True
            )
        return dict(
            train_policy=model.train_policy,
            eval_policy=policy,
            calibration=calibration,
            **score(model, data.scoring, config, policy),
        )
    finally:
        model.train(training)
