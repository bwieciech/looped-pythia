from typing import Dict

import torch
from torch import Tensor
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from looped_pythia.checkpoint import random_states, restore_random
from looped_pythia.config import BATCH_SIZE, ExperimentConfig, POLICIES
from looped_pythia.data import checksum
from looped_pythia.model import LoopedModel, Prediction
from looped_pythia.runtime import precision


def multiplier(completed: int, config: ExperimentConfig) -> float:
    if config.mode == "smoke":
        return 1.0
    if completed < 25:
        return (completed + 1) / 25
    return (config.steps - completed) / (config.steps - 24)


def components(model: LoopedModel, config: ExperimentConfig) -> Dict:
    groups = [dict(params=model.backbone.parameters(), lr=2e-5, weight_decay=0.01)]
    if model.gate is not None:
        groups.append(dict(params=model.gate.parameters(), lr=5e-4, weight_decay=0.0))
    optimizer = AdamW(groups, betas=(0.9, 0.95))
    return dict(
        optimizer=optimizer,
        scheduler=LambdaLR(optimizer, lambda step: multiplier(step, config)),
        scaler=torch.amp.GradScaler(
            config.device, enabled=precision(config.device) == torch.float16
        ),
    )


def penalty(result: Prediction) -> Tensor:
    if result.scores is None:
        return result.loss.new_zeros(())
    return (result.scores.mean() - 0.5).square()


def accumulate(
    model: LoopedModel,
    batch: Tensor,
    config: ExperimentConfig,
    generator: torch.Generator,
    scaler: torch.amp.GradScaler,
) -> dict:
    policy = next(iter(POLICIES[model.train_policy]))
    losses, penalties, probabilities, draws = [], [], [], []
    for inputs in batch.split(config.microbatch):
        result = model(inputs, policy, labels=inputs, generator=generator)
        budget = (
            penalty(result)
            if config.gate_mode == "budgeted"
            else result.loss.new_zeros(())
        )
        objective = (result.loss + budget) / (BATCH_SIZE // config.microbatch)
        scaler.scale(objective).backward()
        losses.append(result.loss.detach())
        penalties.append(budget.detach())
        if result.scores is not None:
            probabilities.append(result.scores.detach())
            draws.append(result.decisions)
        del result
    record = dict(
        loss=torch.stack(losses).mean().item(),
        penalty=torch.stack(penalties).mean().item(),
    )
    if draws:
        scores = torch.cat(probabilities)
        decisions = torch.cat(draws)
        record.update(
            mean_score=scores.mean().item(),
            score_std=scores.std(correction=0).item(),
            repeat_rate=decisions.float().mean().item(),
            draw_checksum=checksum(decisions.cpu()),
        )
    return record


def update(
    model: LoopedModel,
    batch: Tensor,
    config: ExperimentConfig,
    generator: torch.Generator,
    optimizer: AdamW,
    scheduler: LambdaLR,
    scaler: torch.amp.GradScaler,
) -> dict:
    states = random_states(generator)
    for attempt in range(8):
        optimizer.zero_grad(set_to_none=True)
        record = accumulate(model, batch, config, generator, scaler)
        scaler.unscale_(optimizer)
        if model.gate is not None:
            record["gate_gradient"] = torch.nn.utils.get_total_norm(
                [parameter.grad for parameter in model.gate.parameters()]
            ).item()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=not scaler.is_enabled()
        )
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < scale:
            restore_random(states, generator)
            continue
        if not torch.isfinite(norm) or not torch.isfinite(torch.tensor(record["loss"])):
            raise FloatingPointError("Non-finite training loss or gradient norm")
        record.update(learning_rates=scheduler.get_last_lr(), retries=attempt)
        scheduler.step()
        return record
    raise FloatingPointError(f"Eight skipped updates at scale {scaler.get_scale()}")
