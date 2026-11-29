"""Step 6: training loop.

Per step: sample a batch -> forward -> cross-entropy loss -> backward ->
clip gradients -> AdamW update with a warmup + cosine-decay learning rate.
Every eval_interval steps: measure train/val loss, save `last.pt` (for resuming
after a Colab disconnect) and `best.pt` (lowest validation loss), and stop early
once validation loss has not improved for `patience` evaluations.
"""
from __future__ import annotations

import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch

from .config import ModelConfig, TrainConfig
from .dataset import TokenDataset
from .evaluator import Evaluator
from .model import GPT


class Trainer:
    def __init__(self, model_cfg: ModelConfig, train_cfg: TrainConfig, data_dir: str | Path,
                 out_dir: str | Path, device: str | None = None):
        self.mcfg, self.tcfg = model_cfg, train_cfg
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(train_cfg.seed)

        self.train_ds = TokenDataset(Path(data_dir) / "train.bin", model_cfg.block_size, self.device)
        self.val_ds = TokenDataset(Path(data_dir) / "val.bin", model_cfg.block_size, self.device)
        self.model = GPT(model_cfg).to(self.device)
        self.optimizer = self.model.configure_optimizer(
            train_cfg.weight_decay, train_cfg.learning_rate, (train_cfg.beta1, train_cfg.beta2), self.device)

        # Mixed precision on GPU: fp16 on T4 (needs a GradScaler), bf16 where supported.
        use_cuda = self.device.startswith("cuda")
        self.dtype = (torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float16)
        self.autocast = torch.autocast("cuda", dtype=self.dtype) if use_cuda else nullcontext()
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_cuda and self.dtype == torch.float16)

        self.evaluator = Evaluator(self.model, {"train": self.train_ds, "val": self.val_ds},
                                   train_cfg.eval_iters, train_cfg.batch_size, self.autocast)
        self.step, self.best_val, self.bad_evals = 0, float("inf"), 0
        self.history: list[dict] = []

    # ---------------------------------------------------------------- schedule
    def lr_at(self, step: int) -> float:
        c = self.tcfg
        if step < c.warmup_iters:                                   # linear warmup
            return c.learning_rate * (step + 1) / c.warmup_iters
        if step > c.lr_decay_iters:
            return c.min_lr
        ratio = (step - c.warmup_iters) / (c.lr_decay_iters - c.warmup_iters)
        return c.min_lr + 0.5 * (1 + math.cos(math.pi * ratio)) * (c.learning_rate - c.min_lr)

    # ---------------------------------------------------------------- checkpoints
    def save(self, name: str) -> None:
        torch.save({"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                    "scaler": self.scaler.state_dict(), "model_cfg": asdict(self.mcfg),
                    "train_cfg": asdict(self.tcfg), "step": self.step, "best_val": self.best_val,
                    "bad_evals": self.bad_evals, "history": self.history}, self.out_dir / name)

    def resume(self, name: str = "last.pt") -> bool:
        path = self.out_dir / name
        if not path.exists():
            return False
        ck = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ck["model"])
        self.optimizer.load_state_dict(ck["optimizer"])
        self.scaler.load_state_dict(ck["scaler"])
        self.step, self.best_val = ck["step"], ck["best_val"]
        self.bad_evals, self.history = ck["bad_evals"], ck["history"]
        print(f"resumed from step {self.step} (best val {self.best_val:.4f})")
        return True

    # ---------------------------------------------------------------- loop
    def train(self, log_every: int = 20) -> list[dict]:
        c, model = self.tcfg, self.model
        model.train()
        t0 = time.time()
        while self.step <= c.max_iters:
            already_logged = bool(self.history) and self.history[-1]["step"] == self.step  # after resume
            if self.step % c.eval_interval == 0 and not already_logged:
                losses = self.evaluator.estimate_loss()
                rec = {"step": self.step, "train_loss": losses["train"], "val_loss": losses["val"],
                       "val_ppl": math.exp(losses["val"]), "lr": self.lr_at(self.step),
                       "elapsed_s": round(time.time() - t0, 1)}
                self.history.append(rec)
                print(f"step {self.step:5d} | train {rec['train_loss']:.4f} | val {rec['val_loss']:.4f} "
                      f"| val ppl {rec['val_ppl']:.1f}")
                if losses["val"] < self.best_val:
                    self.best_val, self.bad_evals = losses["val"], 0
                    self.save("best.pt")
                else:
                    self.bad_evals += 1
                self.save("last.pt")
                (self.out_dir / "history.json").write_text(json.dumps(self.history, indent=2))
                if self.bad_evals >= c.patience:
                    print(f"early stop: val loss has not improved for {c.patience} evaluations")
                    break
            if self.step == c.max_iters:
                break

            for g in self.optimizer.param_groups:
                g["lr"] = self.lr_at(self.step)
            x, y = self.train_ds.get_batch(c.batch_size)
            with self.autocast:
                _, loss = model(x, y)
            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), c.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.step % log_every == 0:
                print(f"  step {self.step:5d} | loss {loss.item():.4f} | lr {self.lr_at(self.step):.2e}")
            self.step += 1
        return self.history


def load_model(checkpoint: str | Path, device: str = "cpu") -> GPT:
    ck = torch.load(checkpoint, map_location=device)
    model = GPT(ModelConfig(**ck["model_cfg"])).to(device)
    model.load_state_dict(ck["model"])
    return model.eval()
