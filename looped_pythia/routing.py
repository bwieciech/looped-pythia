from typing import Dict

import torch
from torch import Tensor, nn


class RepeatGate(nn.Module):
    def __init__(self, width: int = 512) -> None:
        super().__init__()
        self.normalize = nn.LayerNorm(width, elementwise_affine=False)
        self.project = nn.Linear(width, 1)
        nn.init.normal_(self.project.weight, std=0.01)
        nn.init.zeros_(self.project.bias)

    def forward(self, hidden: Tensor) -> Tensor:
        with torch.autocast(hidden.device.type, enabled=False):
            return self.project(self.normalize(hidden.float())).squeeze(-1).sigmoid()


def sample(scores: Tensor, generator: torch.Generator) -> Tensor:
    return torch.bernoulli(scores.detach(), generator=generator).bool()


def select(first: Tensor, second: Tensor, decisions: Tensor, scores: Tensor) -> Tensor:
    weight = (decisions.float() + (scores - scores.detach())).unsqueeze(-1)
    return (1 - weight) * first + weight * second


def active_mask(active: Tensor, dtype: torch.dtype) -> Tensor:
    length = active.size(1)
    diagonal = torch.eye(length, device=active.device, dtype=torch.bool)
    allowed = (active[:, :, None] & active[:, None, :]).tril() | diagonal
    return torch.zeros_like(allowed[:, None], dtype=dtype).masked_fill_(
        ~allowed[:, None], torch.finfo(dtype).min
    )


def calibrate(scores: Tensor) -> float:
    return torch.quantile(scores.flatten().float(), 0.5).item()


def statistics(scores: Tensor, threshold: float) -> Dict[str, float]:
    spread = scores.std(correction=0).item()
    extreme = ((scores <= 0.01) | (scores >= 0.99)).float().mean().item()
    return dict(
        threshold=threshold,
        mean_score=scores.mean().item(),
        score_std=spread,
        min_score=scores.min().item(),
        max_score=scores.max().item(),
        ties=(scores == threshold).sum().item(),
        uncalibrated_rate=(scores >= 0.5).float().mean().item(),
        saturation_fraction=extreme,
        collapsed=spread < 1e-4,
    )
