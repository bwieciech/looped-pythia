import math
from typing import Any, Dict, List, Optional

import torch
from torch import Tensor
from transformers import PreTrainedTokenizerBase

from looped_pythia.config import EvalPolicy, ExperimentConfig
from looped_pythia.model import LoopedModel, Prediction, load_model, load_tokenizer
from looped_pythia.routing import RepeatGate

PROMPT = "The editor near the reporters"


def token_strip(
    tokenizer: PreTrainedTokenizerBase,
    inputs: Tensor,
    prediction: Prediction,
    threshold: float,
) -> List[dict]:
    return [
        dict(
            position=index,
            text=tokenizer.decode([token]),
            score=score,
            threshold=threshold,
            repeat=decision,
        )
        for index, (token, score, decision) in enumerate(
            zip(
                inputs[0].tolist(),
                prediction.scores[0].tolist(),
                prediction.decisions[0].tolist(),
                strict=True,
            )
        )
    ]


@torch.inference_mode()
def probe(
    model: LoopedModel,
    tokenizer: PreTrainedTokenizerBase,
    eval_policy: EvalPolicy,
    seed: Optional[int] = None,
    rate: Optional[float] = None,
) -> Dict[str, Any]:
    device = next(model.parameters()).device
    prefix = tokenizer.encode(PROMPT, add_special_tokens=False)
    inputs = torch.tensor([prefix], device=device)
    generator = (
        None if seed is None else torch.Generator(device=device).manual_seed(seed)
    )
    prediction = model(
        inputs, eval_policy, generator=generator, random_rate=rate, packed=True
    )
    record = dict(single_token=True)
    if eval_policy == "learned":
        record["strip"] = token_strip(tokenizer, inputs, prediction, model.threshold)
    for word in ("is", "are"):
        tokens = tokenizer.encode(f"{PROMPT} {word}", add_special_tokens=False)
        if tokens[: len(prefix)] != prefix:
            raise ValueError("Tokenizer changed the prompt boundary")
        continuation = tokens[len(prefix) :]
        if len(continuation) == 1:
            logits = prediction.logits[0, -1:]
        else:
            record["single_token"] = False
            if generator is not None:
                generator.manual_seed(seed)
            extended = torch.tensor([tokens[:-1]], device=device)
            logits = model(
                extended,
                eval_policy,
                generator=generator,
                random_rate=rate,
                packed=True,
            ).logits[0, len(prefix) - 1 :]
        record[f"log_{word}"] = (
            logits.float()
            .log_softmax(-1)[range(len(continuation)), continuation]
            .sum()
            .item()
        )
    record["ratio"] = math.exp(record["log_is"] - record["log_are"])
    return record


@torch.inference_mode()
def inspect_checkpoint(config: ExperimentConfig) -> Dict[str, Any]:
    model = load_model("ordinary").to(config.device).eval()
    tokenizer = load_tokenizer()
    layers = model.backbone.gpt_neox.layers
    inputs = torch.tensor(
        [tokenizer.encode(PROMPT, add_special_tokens=False)], device=config.device
    )
    reference = model.backbone(inputs).logits
    count = sum(parameter.numel() for parameter in model.backbone.parameters())
    calls = []
    hooks = [
        layer.register_forward_hook(
            lambda module, args, output: calls.append(layers_by_id[id(module)])
        )
        for layer in layers
    ]
    layers_by_id = {id(layer): index for index, layer in enumerate(layers)}
    traces, examples = {}, {}
    try:
        for policy in ("one", "two", "one"):
            calls.clear()
            logits = model(inputs, policy).logits
            expected = (
                [0, 1, 2, 3, 4, 5] if policy == "one" else [0, 1, 2, 3, 2, 3, 4, 5]
            )
            if calls != expected:
                raise RuntimeError(f"Unexpected execution trace {calls}")
            traces[policy] = calls.copy()
            if policy == "one":
                torch.testing.assert_close(logits, reference, rtol=1e-5, atol=1e-5)
    finally:
        for hook in hooks:
            hook.remove()
    for policy in ("one", "two"):
        examples[policy] = probe(model, tokenizer, policy)
    gate = RepeatGate(model.backbone.config.hidden_size)
    return dict(
        traces=traces,
        examples=examples,
        backbone_parameters=count,
        gate_parameters=sum(parameter.numel() for parameter in gate.parameters()),
    )
