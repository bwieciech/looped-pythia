import time
from statistics import median
from typing import Optional

import torch
from torch import Tensor

from looped_pythia.config import EvalPolicy, ExperimentConfig
from looped_pythia.model import LoopedModel
from looped_pythia.precision import set_compute_dtype


def precision(device: str) -> torch.dtype:
    if device == "cpu":
        return torch.float32
    return (
        torch.bfloat16
        if torch.cuda.is_bf16_supported(including_emulation=False)
        else torch.float16
    )


def configure_precision(model: LoopedModel, device: str) -> None:
    set_compute_dtype(model, precision(device))


def timestamp(device: str) -> float:
    if device == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


@torch.inference_mode()
def benchmark(
    model: LoopedModel,
    blocks: Tensor,
    config: ExperimentConfig,
    eval_policy: EvalPolicy,
    seed: Optional[int],
    rate: Optional[float],
) -> dict:
    device = config.device
    inputs = blocks[: config.microbatch].to(device)
    generator = (
        None if seed is None else torch.Generator(device=device).manual_seed(seed)
    )
    durations = []
    packed = eval_policy in ("learned", "random")
    for iteration in range(40):
        if iteration == 10 and device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = timestamp(device)
        model(
            inputs,
            eval_policy,
            generator=generator,
            random_rate=rate,
            packed=packed,
        )
        elapsed = timestamp(device) - start
        if iteration >= 10:
            durations.append(elapsed)
    return dict(
        execution="packed" if packed else "dense",
        seconds=durations,
        tokens_per_second=median(inputs.numel() / duration for duration in durations),
        peak_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
    )
