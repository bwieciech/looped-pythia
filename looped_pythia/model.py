from typing import Any, Dict, Optional, Tuple

import torch
from tensordict import tensorclass
from torch import Tensor, nn
from transformers import AutoTokenizer, GPTNeoXForCausalLM, PreTrainedTokenizerBase

from looped_pythia.config import (
    MODEL,
    MODEL_REVISION,
    POLICIES,
    EvalPolicy,
    TrainPolicy,
)
from looped_pythia.routing import RepeatGate, active_mask, sample, select


@tensorclass
class Prediction:
    logits: Tensor
    loss: Optional[Tensor]
    scores: Optional[Tensor]
    decisions: Optional[Tensor]


def load_tokenizer() -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)


def load_model(train_policy: TrainPolicy) -> "LoopedModel":
    backbone = GPTNeoXForCausalLM.from_pretrained(
        MODEL, revision=MODEL_REVISION, dtype=torch.float32, attn_implementation="eager"
    )
    return LoopedModel(backbone, train_policy)


class LoopedModel(nn.Module):
    def __init__(self, backbone: GPTNeoXForCausalLM, train_policy: TrainPolicy) -> None:
        super().__init__()
        if len(backbone.gpt_neox.layers) != 6 or train_policy not in POLICIES:
            raise ValueError("Expected six layers and a valid training policy")
        backbone.config.use_cache = False
        backbone.gradient_checkpointing_disable()
        self.backbone = backbone
        self.train_policy = train_policy
        self.gate = (
            RepeatGate(backbone.config.hidden_size) if train_policy == "gated" else None
        )
        self.threshold = 0.5
        self.compute_dtype = torch.float32
        self.running = False

    def repeat(self, hidden: Tensor, arguments: Dict[str, Any]) -> Tensor:
        for index in (2, 3):
            hidden = self.backbone.gpt_neox.layers[index](hidden, **arguments)[0]
        return hidden

    def packed_repeat(
        self, hidden: Tensor, active: Tensor, arguments: Dict[str, Any]
    ) -> Tensor:
        # Ragged sequences run independently, so no padding enters attention.
        result = hidden.clone()
        cosine, sine = arguments["position_embeddings"]
        for row, selected in enumerate(active):
            positions = selected.nonzero().flatten()
            if positions.numel() == 0:
                continue
            states = hidden[row : row + 1, positions]
            present = torch.ones(
                states.shape[:2], dtype=torch.bool, device=hidden.device
            )
            inner = dict(
                arguments,
                position_ids=arguments["position_ids"][:, positions],
                position_embeddings=(cosine[:, positions], sine[:, positions]),
                cache_position=positions,
                attention_mask=active_mask(present, hidden.dtype),
            )
            result[row, positions] = self.repeat(states, inner)[0]
        return result

    def forward(
        self,
        inputs: Tensor,
        eval_policy: EvalPolicy,
        *,
        labels: Optional[Tensor] = None,
        generator: Optional[torch.Generator] = None,
        random_rate: Optional[float] = None,
        packed: bool = False,
        forced: Optional[Tensor] = None,
    ) -> Prediction:
        if self.running or eval_policy not in POLICIES[self.train_policy]:
            raise ValueError("Nested call or invalid evaluation policy")
        if packed and self.training:
            raise ValueError("Packed routing is for evaluation")
        scores = decisions = None

        def route(
            module: nn.Module, args: Tuple[Tensor], arguments: Dict[str, Any]
        ) -> tuple:
            nonlocal scores, decisions
            first = args[0]
            if eval_policy == "two":
                return (self.repeat(first, arguments),), arguments
            if eval_policy == "random":
                if random_rate is None or generator is None:
                    raise ValueError("Random routing needs a rate and generator")
                decisions = sample(
                    first.new_full(inputs.shape, random_rate, dtype=torch.float32),
                    generator,
                )
            else:
                scores = self.gate(first)
                if forced is not None:
                    decisions = forced.detach().bool()
                elif self.training:
                    if generator is None:
                        raise ValueError("Supply the gate generator during training")
                    decisions = sample(scores, generator)
                else:
                    decisions = scores >= self.threshold
            if packed:
                combined = self.packed_repeat(first, decisions, arguments)
            else:
                second = self.repeat(
                    first,
                    dict(arguments, attention_mask=active_mask(decisions, first.dtype)),
                )
                if self.training and scores is not None:
                    combined = select(first, second, decisions, scores)
                else:
                    combined = torch.where(decisions[..., None], second, first)
            return (combined,), arguments

        handle = None
        if eval_policy != "one":
            handle = self.backbone.gpt_neox.layers[4].register_forward_pre_hook(
                route, with_kwargs=True
            )
        self.running = True
        try:
            # Eager NeoX forms unscaled QK products. An outer autocast must not
            # round QKV or overflow the product before attention scales it.
            with torch.autocast(inputs.device.type, enabled=False, cache_enabled=False):
                output = self.backbone(inputs, labels=labels, use_cache=False)
        finally:
            self.running = False
            if handle is not None:
                handle.remove()
        return Prediction(output.logits, output.loss, scores, decisions, batch_size=[])
