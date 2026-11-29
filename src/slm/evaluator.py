"""Step 7: evaluation — average loss on held-out data and perplexity = exp(loss)."""
from __future__ import annotations

import math
from contextlib import nullcontext

import torch

from .dataset import TokenDataset


class Evaluator:
    def __init__(self, model, datasets: dict[str, TokenDataset], eval_iters: int, batch_size: int,
                 autocast=None, seed: int = 0):
        self.model, self.datasets = model, datasets
        self.eval_iters, self.batch_size = eval_iters, batch_size
        self.autocast = autocast or nullcontext()
        self.seed = seed

    @torch.no_grad()
    def estimate_loss(self) -> dict[str, float]:
        """Mean loss over eval_iters fixed-seed batches per split (same batches every call)."""
        was_training = self.model.training
        self.model.eval()
        out = {}
        for split, ds in self.datasets.items():
            g = torch.Generator().manual_seed(self.seed)
            losses = []
            for _ in range(self.eval_iters):
                x, y = ds.get_batch(self.batch_size, generator=g)
                with self.autocast:
                    _, loss = self.model(x, y)
                losses.append(loss.item())
            out[split] = sum(losses) / len(losses)
        if was_training:
            self.model.train()
        return out

    @staticmethod
    def perplexity(loss: float) -> float:
        return math.exp(loss)
