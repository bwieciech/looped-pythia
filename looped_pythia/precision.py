from functools import partial

import torch
from torch import Tensor
from torch.nn import functional

from looped_pythia.model import LoopedModel


def precision_scope(device: str) -> str:
    if device == "cpu":
        return "FP32"
    return "MLP, attention output and centered vocabulary projection, FP32 elsewhere"


def centered_projection(weight: Tensor, dtype: torch.dtype, hidden: Tensor) -> Tensor:
    # Every class shares this potentially large offset. Subtract before rounding,
    # then restore it in FP32 to preserve logits as well as softmax probabilities.
    mean = weight.mean(dim=0, keepdim=True)
    offset = functional.linear(hidden, mean)
    with torch.autocast(hidden.device.type, dtype, cache_enabled=False):
        residual = functional.linear(hidden, weight - mean)
    return offset + residual


def attention_output(
    weight: Tensor, bias: Tensor, dtype: torch.dtype, hidden: Tensor
) -> Tensor:
    with torch.autocast(hidden.device.type, dtype, cache_enabled=False):
        output = functional.linear(hidden, weight, bias)
    # NeoX adds this branch to the MLP before adding the FP32 residual stream.
    return output.float()


def set_compute_dtype(model: LoopedModel, dtype: torch.dtype) -> None:
    if model.compute_dtype == dtype:
        return
    if model.compute_dtype != torch.float32:
        for layer in model.backbone.gpt_neox.layers:
            del layer.mlp.forward
            del layer.attention.dense.forward
        del model.backbone.embed_out.forward
    model.compute_dtype = dtype
    if dtype == torch.float32:
        return
    for layer in model.backbone.gpt_neox.layers:
        layer.mlp.forward = torch.autocast(
            model.backbone.device.type, dtype, cache_enabled=False
        )(layer.mlp.forward)
        output = layer.attention.dense
        output.forward = partial(attention_output, output.weight, output.bias, dtype)
    head = model.backbone.embed_out
    head.forward = partial(centered_projection, head.weight, dtype)
