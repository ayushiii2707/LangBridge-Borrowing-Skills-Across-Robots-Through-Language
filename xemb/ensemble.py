"""Temporal ensembling from ACT (Zhao et al., arXiv 2304.13705, Algorithm 2; code tonyzhaozh/act).

Query the policy every control step and average all chunk predictions made for the current step with
weights exp(-m*i), where i=0 is the OLDEST prediction and m=0.01 as in the released code.
"""
import numpy as np


class TemporalEnsembler:
    def __init__(self, m: float = 0.01):
        self.m, self.chunks, self.t = m, [], 0   # chunks: (query step, (H, act_dim))

    def step(self, chunk) -> np.ndarray:
        """Add the chunk predicted at the current step and return the action to execute now."""
        self.chunks.append((self.t, np.asarray(chunk, dtype=np.float64)))
        self.chunks = [(s, c) for s, c in self.chunks if self.t - s < len(c)]   # oldest first
        preds = np.stack([c[self.t - s] for s, c in self.chunks])
        w = np.exp(-self.m * np.arange(len(preds)))
        self.t += 1
        return ((w / w.sum()) @ preds).astype(np.float32)
