"""Instruction-token lookup, optionally with several wordings per instruction.

`canonical` reproduces the primary sweep: one string per instruction. `para-train` / `para-test`
draw from the wordings in `xemb.language` (data/features*/text_para.pt, built by scripts/cache_text.py).
Sampling uses its own RNG stream, so it never perturbs the frame-sampling streams that keep the
conditions matched.
"""
from __future__ import annotations

import numpy as np
import torch

from .backbone import FEAT_DIR

BLANK = 4


class TextBank:
    def __init__(self, tokens, mask, rows_by_idx):
        self.tokens, self.mask, self.rows = tokens.float(), mask, rows_by_idx

    @classmethod
    def canonical(cls):
        t = torch.load(f"{FEAT_DIR}/text.pt")
        return cls(t["tokens"], t["mask"], [[i] for i in range(5)])

    @classmethod
    def phrasings(cls, split):
        t = torch.load(f"{FEAT_DIR}/text_para.pt")
        return cls(t[f"{split}_tokens"], t[f"{split}_mask"], t[f"{split}_rows"])

    def lookup(self, idx, rng=None, k=None):
        """idx: array of instruction indices. Random wording if rng; else wording k[j] (mod count), k an int or per-item array."""
        idx = np.asarray(idx)
        ks = np.broadcast_to(np.asarray(0 if k is None else k), idx.shape)
        rows = []
        for j, i in enumerate(idx):
            r = self.rows[int(i)]
            rows.append(r[int(rng.integers(len(r)))] if rng is not None else r[int(ks[j]) % len(r)])
        rows = torch.as_tensor(rows)
        return self.tokens[rows], self.mask[rows]
