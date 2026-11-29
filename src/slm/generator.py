"""Step 8: inference — autoregressive sampling with temperature and top-k."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .tokenizer import BPETokenizer


class Generator:
    def __init__(self, model, tokenizer: BPETokenizer, device: str = "cpu"):
        self.model, self.tokenizer, self.device = model.eval(), tokenizer, device

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 150, temperature: float = 0.8,
                 top_k: int | None = 40, seed: int | None = None) -> str:
        if seed is not None:
            torch.manual_seed(seed)
        idx = torch.tensor([self.tokenizer.encode(prompt)], dtype=torch.long, device=self.device)
        block = self.model.cfg.block_size
        for _ in range(max_new_tokens):
            logits, _ = self.model(idx[:, -block:])          # crop to the context window
            logits = logits[:, -1, :] / max(temperature, 1e-6)  # last position; <1 sharpens, >1 flattens
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")  # keep only the k most likely tokens
            next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return self.tokenizer.decode(idx[0].tolist())
