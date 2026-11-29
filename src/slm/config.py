"""Hyper-parameters for the model and the training run, kept in one place."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class ModelConfig:
    vocab_size: int = 4096     # must match the trained tokenizer
    block_size: int = 256      # context length in tokens
    n_layer: int = 6           # transformer blocks
    n_head: int = 6            # attention heads per block
    n_embd: int = 384          # embedding width (n_embd / n_head = 64 per head)
    dropout: float = 0.2       # high because the dataset is tiny (overfitting control)
    bias: bool = False         # no bias in Linear/LayerNorm: slightly better and smaller


@dataclass
class TrainConfig:
    batch_size: int = 32
    max_iters: int = 3000
    eval_interval: int = 100   # evaluate + checkpoint every N steps
    eval_iters: int = 50       # batches averaged per evaluation
    learning_rate: float = 6e-4
    min_lr: float = 6e-5
    warmup_iters: int = 100
    lr_decay_iters: int = 3000
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    patience: int = 8          # early stop after N evals without val improvement
    seed: int = 1337


def save_configs(path: str | Path, model_cfg: ModelConfig, train_cfg: TrainConfig) -> None:
    Path(path).write_text(json.dumps({"model": asdict(model_cfg), "train": asdict(train_cfg)}, indent=2))


def load_configs(path: str | Path) -> tuple[ModelConfig, TrainConfig]:
    data = json.loads(Path(path).read_text())
    return ModelConfig(**data["model"]), TrainConfig(**data["train"])
