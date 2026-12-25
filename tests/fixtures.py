import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from looped_pythia.config import TrainPolicy
from looped_pythia.model import LoopedModel


def tiny(policy: TrainPolicy = "gated") -> LoopedModel:
    torch.manual_seed(7)
    config = GPTNeoXConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=6,
        num_attention_heads=2,
        max_position_embeddings=256,
        attn_implementation="eager",
    )
    return LoopedModel(GPTNeoXForCausalLM(config), policy)


class Tokenizer:
    def encode(self, text: str, **kwargs) -> list:
        return [len(word) for word in text.split()]

    def decode(self, tokens: list) -> str:
        return str(tokens[0])


def prepared():
    from looped_pythia.data import Split, PreparedData

    train = Split(torch.arange(16 * 6).view(16, 6) % 32, 96, batch_size=[])
    validation = Split(train.blocks[:12], 72, batch_size=[])
    return PreparedData(
        train,
        validation,
        torch.arange(15, -1, -1),
        validation.blocks[:4],
        validation.blocks[4:],
        42,
        "smoke",
        batch_size=[],
    )
