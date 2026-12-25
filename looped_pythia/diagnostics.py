import json
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.nn import functional

from looped_pythia.checkpoint import restore
from looped_pythia.config import RANDOM_SEEDS
from looped_pythia.data import PreparedData
from looped_pythia.experiment import write_json
from looped_pythia.model import LoopedModel, load_model


def target_losses(logits: Tensor, inputs: Tensor) -> Tensor:
    return functional.cross_entropy(
        logits[:, :-1].flatten(0, 1), inputs[:, 1:].flatten(), reduction="none"
    ).reshape_as(inputs[:, 1:])


def batch_predictions(
    model: LoopedModel, inputs: Tensor, rate: float, generators: List[torch.Generator]
) -> pd.DataFrame:
    learned = model(inputs, "learned", packed=True)
    columns = {
        "score": learned.scores[:, :-1],
        "repeat": learned.decisions[:, :-1],
        "loss_E": target_losses(learned.logits, inputs),
    }
    del learned
    columns["loss_F"] = target_losses(model(inputs, "one").logits, inputs)
    columns["loss_G"] = target_losses(model(inputs, "two").logits, inputs)
    random_losses = []
    for generator in generators:
        prediction = model(
            inputs, "random", random_rate=rate, generator=generator, packed=True
        )
        random_losses.append(target_losses(prediction.logits, inputs))
        del prediction
    columns["loss_H"] = torch.stack(random_losses).double().mean(dim=0)
    return pd.DataFrame(
        {name: values.flatten().numpy() for name, values in columns.items()}
    )


def block_comparison(blocks: pd.DataFrame, groups: pd.DataFrame) -> dict:
    return dict(
        block_ids=blocks["block_id"].tolist(),
        gated_beats_random=int((blocks.loss_E < blocks.loss_H).sum()),
        skip_beats_gated=int((blocks.loss_F < blocks.loss_E).sum()),
        groups=groups.to_dict("records"),
    )


def loss_groups(predictions: pd.DataFrame) -> pd.DataFrame:
    differences = pd.DataFrame(
        dict(
            change_E_H=predictions.loss_E - predictions.loss_H,
            change_G_F=predictions.loss_G - predictions.loss_F,
        )
    )
    selected = predictions["repeat"]
    groups = {
        "Skip": differences[~selected],
        "Repeat": differences[selected],
        "All": differences,
    }
    # Rank only after all routes and losses have been computed.
    ordered = predictions.score.to_numpy().argsort(kind="stable")
    for index, positions in enumerate(np.array_split(ordered, 5), 1):
        groups[f"Score Q{index}"] = differences.iloc[positions]
    return (
        pd.DataFrame(
            [
                dict(group=name, n=len(rows), **rows.mean().to_dict())
                for name, rows in groups.items()
            ]
        )
        .astype(object)
        .where(lambda frame: frame.notna(), None)
    )


@torch.inference_mode()
def routing_diagnostic(run: Path, data: PreparedData, rate: float) -> dict:
    model = load_model("gated")
    restore(run / "gated.pt", model)
    model.eval()
    sample = np.random.default_rng(int(data.seed)).choice(
        len(data.scoring), 192, replace=False
    )
    sample.sort()
    generators = [torch.Generator().manual_seed(seed) for seed in RANDOM_SEEDS]
    predictions = pd.concat(
        [
            batch_predictions(model, inputs, rate, generators)
            for inputs in data.scoring[sample].split(2)
        ],
        ignore_index=True,
    )
    targets = data.scoring.size(1) - 1
    blocks = predictions.groupby(predictions.index // targets).mean()
    blocks["block_id"] = sample + len(data.calibration)
    return block_comparison(blocks, loss_groups(predictions))


def prepare_plot_data(
    path: Path, results: dict, data: Optional[PreparedData] = None
) -> None:
    additions = {}
    log = path / "gated.json"
    if "training_rates" not in results and log.is_file():
        training = json.loads(log.read_text())["training"]
        additions["training_rates"] = [step["repeat_rate"] for step in training]

    manifest = results["manifest"]
    config = manifest["settings"]["config"]
    budgeted = config.get("gate_mode", "budgeted") == "budgeted"
    if config["mode"] == "full" and budgeted and "diagnostic" not in results:
        groups = path / "validation-groups.csv"
        blocks = path / "validation-blocks.csv"
        if groups.is_file() and blocks.is_file():
            additions["diagnostic"] = block_comparison(
                pd.read_csv(blocks), pd.read_csv(groups)
            )
        elif data is not None and (path / "gated.pt").is_file():
            additions["diagnostic"] = routing_diagnostic(
                path, data, manifest["random_rate"]
            )

    results.update(additions)
    if additions and data is not None:
        write_json(
            path / "results.json", {k: v for k, v in results.items() if k != "manifest"}
        )
