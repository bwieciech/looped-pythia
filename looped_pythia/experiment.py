import gc
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from typing import Optional, Union

import torch

from looped_pythia.checkpoint import restore
from looped_pythia.config import (
    BATCH_SIZE,
    BLOCK_SIZE,
    DATA_REVISION,
    DATASET,
    MODEL,
    MODEL_REVISION,
    POLICIES,
    RANDOM_SEEDS,
    SUBSET,
    ExperimentConfig,
    TrainPolicy,
)
from looped_pythia.data import PreparedData, prepare_data, read_split
from looped_pythia.evaluate import score
from looped_pythia.model import load_model, load_tokenizer
from looped_pythia.probe import PROMPT, inspect_checkpoint, probe
from looped_pythia.precision import precision_scope
from looped_pythia.runtime import configure_precision, benchmark, precision
from looped_pythia.train import train_arm


def settings(config: ExperimentConfig) -> dict:
    return dict(
        config=config.run_config(),
        model=MODEL,
        model_revision=MODEL_REVISION,
        dataset=DATASET,
        subset=SUBSET,
        data_revision=DATA_REVISION,
        device=(
            torch.cuda.get_device_name()
            if config.device == "cuda"
            else platform.machine()
        ),
        precision=str(precision(config.device)),
        precision_scope=precision_scope(config.device),
        cuda=torch.version.cuda,
        python=platform.python_version(),
        versions={
            name: version(name)
            for name in (
                "looped-pythia",
                "torch",
                "transformers",
                "numpy",
                "pyarrow",
                "tensordict",
                "tokenizers",
                "huggingface-hub",
            )
        },
        random_seeds=list(RANDOM_SEEDS),
        steps=config.steps,
        batch_size=BATCH_SIZE,
        block_size=BLOCK_SIZE,
        warmup=0 if config.mode == "smoke" else 25,
        validation_steps=list(config.validation_steps),
        optimizer=dict(
            name="AdamW",
            rates=[2e-5, 5e-4],
            betas=[0.9, 0.95],
            decay=[0.01, 0],
            clip=1.0,
        ),
        budget=0.5 if config.gate_mode == "budgeted" else None,
        penalty_weight=1.0 if config.gate_mode == "budgeted" else 0.0,
        timing=dict(warmup=10, iterations=30),
        prompt=PROMPT,
    )


def write_json(path: Path, record: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False))
    temporary.replace(path)


def load_results(run: Union[str, Path]) -> dict:
    path = Path(run)
    return dict(
        manifest=json.loads((path / "manifest.json").read_text()),
        **json.loads((path / "results.json").read_text()),
    )


def evaluate_arm(
    run: Path,
    policy: TrainPolicy,
    config: ExperimentConfig,
    blocks: torch.Tensor,
    rate: float,
    results: dict,
) -> None:
    tokenizer = load_tokenizer()
    model = load_model(policy)
    restore(run / f"{policy}.pt", model)
    model.to(config.device).eval()
    configure_precision(model, config.device)
    for eval_policy, cell in POLICIES[policy].items():
        for seed in RANDOM_SEEDS if cell == "H" else (None,):
            target = rate if cell == "H" else None
            values = score(model, blocks, config, eval_policy, seed, target)
            timing = benchmark(model, blocks, config, eval_policy, seed, target)
            example = probe(model, tokenizer, eval_policy, seed, target)
            if cell == "E":
                results["routes"] = example.pop("strip")
            identity = dict(
                cell=cell, seed=seed, train_policy=policy, eval_policy=eval_policy
            )
            results["matrix"].append(dict(**identity, **values, **timing))
            results["probe"].append(dict(**identity, **example))


def training_runs(
    run: Path, config: ExperimentConfig, data: PreparedData, manifest: dict
) -> dict:
    progress = {}
    initial = None
    for policy in POLICIES:
        arm = train_arm(config, data, policy, run / f"{policy}.pt", initial)
        initial = arm["initial"]
        progress[policy] = arm
        write_json(run / f"{policy}.json", arm)
        gc.collect()
    manifest["initial_checksum"] = initial
    manifest["references"] = {
        key: progress[key]["validation"][0] for key in ("ordinary", "fixed")
    }
    manifest["training_seconds"] = {
        key: value["seconds"] for key, value in progress.items()
    }
    manifest["calibration"] = [
        row["calibration"] for row in progress["gated"]["validation"]
    ]
    final = progress["gated"]["validation"][-1]
    manifest.update(
        threshold=final["threshold"],
        random_rate=final["repeat_rate"],
        training_inputs=config.steps * BATCH_SIZE * BLOCK_SIZE,
        training_targets=config.steps * BATCH_SIZE * (BLOCK_SIZE - 1),
    )
    write_json(run / "manifest.json", manifest)
    return progress


def run_experiment(
    config: ExperimentConfig,
    output: Union[str, Path] = "runs",
    *,
    data: Optional[PreparedData] = None,
    inspection: Optional[dict] = None,
) -> Path:
    if config.mode == "full" and config.device != "cuda":
        raise ValueError("Full runs require a CUDA GPU")
    data = prepare_data(config) if data is None else data
    data.check(config)
    manifest = dict(
        settings=settings(config), splits=data.summary(), order=data.order.tolist()
    )
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[
        :16
    ]
    run = Path(output) / f"{config.mode}-{digest}"
    run.mkdir(parents=True, exist_ok=True)
    if (run / "results.json").exists():
        return run
    inspection = inspect_checkpoint(config) if inspection is None else inspection
    manifest.update(
        inspection=inspection, split="validation" if config.mode == "smoke" else "test"
    )
    write_json(run / "manifest.json", manifest)
    progress = training_runs(run, config, data, manifest)
    blocks = data.scoring
    if config.mode == "full":
        test = read_split("test", load_tokenizer())
        manifest["splits"]["test"] = test.summary()
        blocks = test.blocks
    results = dict(
        validation=[row for arm in progress.values() for row in arm["validation"]],
        matrix=[],
        probe=[
            dict(cell=f"initial-{key}", seed=None, **value)
            for key, value in inspection["examples"].items()
        ],
    )
    for policy in POLICIES:
        evaluate_arm(run, policy, config, blocks, manifest["random_rate"], results)
        gc.collect()
    write_json(run / "manifest.json", manifest)
    write_json(run / "results.json", results)
    return run
