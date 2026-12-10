"""Project-wide paths and constants shared by the notebooks and scripts."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
DATASET_PATH = DATA_DIR / "bitext_qwen"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CONFIGS_DIR = PROJECT_ROOT / "configs"

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
SEED = 42

# Attention projections adapted by LoRA (Step 3 of the brief).
ATTENTION_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]


@dataclass
class TrainConfig:
    """Every hyperparameter of one fine-tuning run, loaded from a YAML file."""

    run_name: str
    method: str  # "lora" or "qlora"
    model_id: str = MODEL_ID
    seed: int = SEED

    # Data
    train_samples: int | None = None  # None = full train split
    eval_samples: int | None = None  # None = full validation split
    max_length: int = 512

    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: list(ATTENTION_MODULES))

    # Optimisation
    num_train_epochs: int = 10
    learning_rate: float = 2e-4
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 16
    gradient_accumulation_steps: int = 2
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    weight_decay: float = 0.0
    optim: str = "adamw_torch_fused"
    gradient_checkpointing: bool = True
    logging_steps: int = 20

    # Early stopping on the validation loss
    early_stopping_patience: int = 2
    early_stopping_threshold: float = 0.0

    @property
    def output_dir(self) -> Path:
        return OUTPUTS_DIR / self.run_name

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainConfig":
        with open(path, encoding="utf-8") as f:
            return cls(**yaml.safe_load(f))
