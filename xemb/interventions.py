"""Label interventions applied to the *source-robot* (Panda) demonstrations.

Every function maps the true instruction index of each Panda episode to the label the policy is
shown. The trajectories never change, so any difference between conditions is caused by the
labels alone. Instruction indices follow `xemb.env.COMBOS`:
    0 red->left, 1 red->right, 2 blue->left, 3 blue->right, 4 blank.

Condition  | Panda label shown              | Question it answers
-----------|--------------------------------|---------------------------------------------------
correct    | the true instruction           | reference
shuffled   | random permutation (balanced)  | do labels matter at all? (label noise, destroys structure)
swap_dest  | left <-> right (consistent)    | does the policy follow the label or the trajectory? a systematic, learnable lie
swap_color | red <-> blue (consistent)      | same, along the object axis
blank      | blank token                    | is the language channel needed, or only the trajectories?

`swap_*` separates "wrong labels add noise" (shuffled) from "wrong labels are followed" (a consistent
mapping can be learned, so a language-following policy will carry out the swapped behaviour).
"""
from __future__ import annotations

import numpy as np

BLANK = 4
N_INSTR = 4


def correct(true_idx):
    return np.asarray(true_idx).copy()


def balanced_shuffle(true_idx, seed=12345):
    """Permute labels across episodes; preserves each instruction's frequency. Returns (labels, n_unchanged)."""
    t = np.asarray(true_idx)
    new = t[np.random.default_rng(seed).permutation(len(t))]
    return new, int((new == t).sum())


def swap_dest(true_idx):
    """left <-> right (index XOR 1): red->left <-> red->right, blue->left <-> blue->right."""
    return np.asarray(true_idx) ^ 1


def swap_color(true_idx):
    """red <-> blue (index XOR 2)."""
    return np.asarray(true_idx) ^ 2


def blank(true_idx):
    return np.full(len(true_idx), BLANK)


def apply(name, true_idx, seed=12345):
    """Return (labels, info) for a named intervention."""
    t = np.asarray(true_idx)
    if name == "correct":
        return correct(t), {}
    if name == "shuffled":
        lab, kept = balanced_shuffle(t, seed)
        return lab, dict(unchanged=f"{kept}/{len(t)}", counts=np.bincount(lab, minlength=N_INSTR).tolist())
    if name == "swap_dest":
        return swap_dest(t), {}
    if name == "swap_color":
        return swap_color(t), {}
    if name == "blank":
        return blank(t), {}
    raise ValueError(f"unknown intervention: {name}")
