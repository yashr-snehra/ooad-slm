"""Step 4: dataset preparation.

- Encode the corpus to token ids and store them as uint16 arrays (.bin files).
- Split train/validation by interleaved blocks: every 10th block of tokens goes
  to validation. A plain "last 10%" split would put only the appendix and the
  Selected Answers in validation, which is a different distribution from the chapters.
- Training batches are random windows of block_size tokens; the target is the
  same window shifted one token right (next-token prediction).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .tokenizer import BPETokenizer


def prepare_splits(corpus_path: str | Path, tokenizer: BPETokenizer, out_dir: str | Path,
                   val_every: int = 10, chunk_tokens: int = 2048) -> dict:
    text = Path(corpus_path).read_text(encoding="utf-8")
    ids = np.array(tokenizer.encode(text), dtype=np.uint16)
    chunks = [ids[i:i + chunk_tokens] for i in range(0, len(ids), chunk_tokens)]
    val = [c for i, c in enumerate(chunks) if i % val_every == val_every - 1]
    train = [c for i, c in enumerate(chunks) if i % val_every != val_every - 1]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.concatenate(train).tofile(out / "train.bin")
    np.concatenate(val).tofile(out / "val.bin")
    stats = {"total_tokens": int(len(ids)), "train_tokens": int(sum(map(len, train))),
             "val_tokens": int(sum(map(len, val))), "vocab_size": tokenizer.vocab_size,
             "chars_per_token": round(len(text) / len(ids), 2)}
    (out / "meta.json").write_text(json.dumps(stats, indent=2))
    return stats


class TokenDataset:
    """Serves random (input, target) windows from a .bin token file."""

    def __init__(self, bin_path: str | Path, block_size: int, device: str = "cpu"):
        self.data = np.fromfile(bin_path, dtype=np.uint16)
        self.block_size = block_size
        self.device = device

    def __len__(self) -> int:
        return len(self.data)

    def get_batch(self, batch_size: int, generator: torch.Generator | None = None):
        ix = torch.randint(len(self.data) - self.block_size - 1, (batch_size,), generator=generator)
        x = torch.stack([torch.from_numpy(self.data[i:i + self.block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(self.data[i + 1:i + 1 + self.block_size].astype(np.int64)) for i in ix])
        if self.device.startswith("cuda"):
            return x.pin_memory().to(self.device, non_blocking=True), y.pin_memory().to(self.device, non_blocking=True)
        return x.to(self.device), y.to(self.device)
