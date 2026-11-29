"""Step 3: tokenization — a byte-level BPE tokenizer written from scratch.

How it works
1. Pre-tokenize: split text into word-like pieces with a GPT-2 style regex,
   so merges never cross word boundaries ("the" and " the" stay separate pieces).
2. Start from bytes: every piece is a sequence of byte ids 0..255, so any text
   (even unseen symbols) can be encoded — no "unknown" token is ever needed.
3. Train: repeatedly find the most frequent adjacent pair of ids across the
   corpus and merge it into a new id, until the vocabulary reaches vocab_size.
4. Encode: apply the learned merges in the order they were learned.
5. Decode: map ids back to bytes and decode UTF-8.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import regex as re

GPT2_SPLIT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


class BPETokenizer:
    def __init__(self, special_tokens: tuple[str, ...] = ("<|endoftext|>",)):
        self.pattern = re.compile(GPT2_SPLIT)
        self.merges: dict[tuple[int, int], int] = {}     # (a, b) -> new id, in learned order
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special_tokens = list(special_tokens)
        self.special_ids: dict[str, int] = {}
        self._cache: dict[str, list[int]] = {}

    # ---------------------------------------------------------------- training
    def train(self, text: str, vocab_size: int = 4096, verbose: bool = False) -> None:
        n_merges = vocab_size - 256 - len(self.special_tokens)
        # Work on unique pieces weighted by frequency: far faster than the raw stream.
        piece_counts = Counter(self.pattern.findall(text))
        words = [list(p.encode("utf-8")) for p in piece_counts]
        freqs = list(piece_counts.values())

        pair_counts: Counter = Counter()
        where: dict[tuple[int, int], set[int]] = defaultdict(set)   # pair -> words containing it
        for wi, w in enumerate(words):
            for pair in zip(w, w[1:]):
                pair_counts[pair] += freqs[wi]
                where[pair].add(wi)

        for step in range(n_merges):
            if not pair_counts:
                break
            best = max(pair_counts, key=pair_counts.get)
            if pair_counts[best] < 2:
                break
            new_id = 256 + step
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
            # Update only the words that contain the merged pair.
            for wi in list(where[best]):
                w, f = words[wi], freqs[wi]
                for pair in zip(w, w[1:]):                 # remove old pair counts
                    pair_counts[pair] -= f
                    if pair_counts[pair] <= 0:
                        del pair_counts[pair]
                w = self._merge(w, best, new_id)
                words[wi] = w
                for pair in zip(w, w[1:]):                 # add new pair counts
                    pair_counts[pair] += f
                    where[pair].add(wi)
            del where[best]
            if verbose and (step + 1) % 500 == 0:
                print(f"merge {step + 1}/{n_merges}: {self.vocab[new_id]!r}")

        for tok in self.special_tokens:
            self.special_ids[tok] = len(self.vocab)
            self.vocab[len(self.vocab)] = tok.encode("utf-8")
        self._cache.clear()

    @staticmethod
    def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        out, i = [], 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    # ---------------------------------------------------------------- encode / decode
    def _encode_piece(self, piece: str) -> list[int]:
        if piece in self._cache:
            return self._cache[piece]
        ids = list(piece.encode("utf-8"))
        while len(ids) >= 2:
            # pick the pair that was learned earliest (lowest merge id)
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = self._merge(ids, pair, self.merges[pair])
        self._cache[piece] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        if self.special_ids:
            parts = re.split("(" + "|".join(re.escape(t) for t in self.special_ids) + ")", text)
        else:
            parts = [text]
        for part in parts:
            if part in self.special_ids:
                ids.append(self.special_ids[part])
            elif part:
                for piece in self.pattern.findall(part):
                    ids.extend(self._encode_piece(piece))
        return ids

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    # ---------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        data = {"merges": [[a, b, n] for (a, b), n in self.merges.items()],
                "special_tokens": self.special_ids}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls(special_tokens=tuple(data["special_tokens"]))
        for a, b, n in data["merges"]:
            tok.merges[(a, b)] = n
            tok.vocab[n] = tok.vocab[a] + tok.vocab[b]
        for t, i in data["special_tokens"].items():
            tok.special_ids[t] = i
            tok.vocab[i] = t.encode("utf-8")
        return tok
