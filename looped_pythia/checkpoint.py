import hashlib
import random
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from looped_pythia.model import LoopedModel


def backbone_checksum(model: LoopedModel) -> str:
    digest = hashlib.sha256()
    for parameter in model.backbone.parameters():
        digest.update(parameter.detach().cpu().contiguous().numpy())
    return digest.hexdigest()


def random_states(generator: torch.Generator) -> dict:
    name, keys, position, gaussian, cached = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(name, keys.tolist(), position, gaussian, cached),
        cpu=torch.get_rng_state(),
        gate=generator.get_state(),
        cuda=torch.cuda.get_rng_state_all() if generator.device.type == "cuda" else [],
    )


def restore_random(states: dict, generator: torch.Generator) -> None:
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["cpu"])
    generator.set_state(states["gate"])
    if states["cuda"]:
        torch.cuda.set_rng_state_all(states["cuda"])


def save(
    path: Path,
    model: LoopedModel,
    components: Dict,
    generator: torch.Generator,
    progress: dict,
) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(
        dict(
            model=model.state_dict(),
            threshold=model.threshold,
            components={key: value.state_dict() for key, value in components.items()},
            random=random_states(generator),
            progress=progress,
        ),
        temporary,
    )
    temporary.replace(path)


def restore(path: Path, model: LoopedModel) -> dict:
    record = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(record.pop("model"))
    model.threshold = record.pop("threshold")
    return record
