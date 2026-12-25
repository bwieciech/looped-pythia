from typing import Dict, Literal, Tuple

import torch
from pydantic import BaseModel, ConfigDict

MODEL = "EleutherAI/pythia-70m"
MODEL_REVISION = "a39f36b100fe8a5377810d56c3f4789b9c53ac42"
DATASET = "Salesforce/wikitext"
DATA_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
SUBSET = "wikitext-2-raw-v1"
BLOCK_SIZE = 256
BATCH_SIZE = 8
RANDOM_SEEDS = (101, 102, 103)
TrainPolicy = Literal["ordinary", "fixed", "gated"]
EvalPolicy = Literal["one", "two", "learned", "random"]
POLICIES: Dict[TrainPolicy, Dict[EvalPolicy, str]] = {
    "ordinary": {"one": "A", "two": "B"},
    "fixed": {"two": "D", "one": "C"},
    "gated": {"learned": "E", "one": "F", "two": "G", "random": "H"},
}


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    mode: Literal["smoke", "full"] = "smoke"
    gate_mode: Literal["budgeted", "unconstrained"] = "budgeted"
    microbatch: Literal[1, 2] = 2
    seed: int = 42
    gate_seed: int = 43
    device: Literal["cuda", "cpu"] = "cuda" if torch.cuda.is_available() else "cpu"

    def run_config(self) -> dict:
        # Preserve the directory hashes and checkpoint identities of budgeted runs.
        if self.gate_mode == "budgeted":
            return self.model_dump(exclude={"gate_mode"})
        return self.model_dump()

    @property
    def steps(self) -> int:
        return 2 if self.mode == "smoke" else 500

    @property
    def validation_steps(self) -> Tuple[int, ...]:
        return (0, 2) if self.mode == "smoke" else (0, 100, 200, 300, 400, 500)

    @property
    def calibration_blocks(self) -> int:
        return 4 if self.mode == "smoke" else 32
