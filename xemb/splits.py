"""Frozen split definition. Layouts are split BEFORE instruction variants are generated;
all instruction variants of one layout always live in the same split.

Seed ranges are disjoint by construction, so layout IDs never overlap across splits.
"""
from .env import Layout, COMBOS

HELDOUT_DEFAULT = ("red", "right")

# name: (prefix, seed_base, n_layouts). v2 extends v1 with the SAME seed bases, so the first 40 Sawyer-train
# layouts and the first 50 test layouts are identical in both versions (v1 results stay comparable).
SPLIT_SETS = {
    "v1": {
        "panda_train": ("P", 100_000, 100),   # 100 layouts x 4 instructions = 400 Panda demos (100/combination)
        "sawyer_train": ("S", 200_000, 40),   # 40 layouts x 3 seen instructions = 120 Sawyer demos
        "dev": ("D", 300_000, 20),
        "test": ("T", 400_000, 50),
    },
    "lite": {                                 # fits an 8 GB laptop: half the Panda data, 10 dev layouts; subsets of v1
        "panda_train": ("P", 100_000, 50),
        "sawyer_train": ("S", 200_000, 40),
        "dev": ("D", 300_000, 10),
        "test": ("T", 400_000, 50),
    },
    "v2": {
        "panda_train": ("P", 100_000, 100),
        "sawyer_train": ("S", 200_000, 120),  # 3x the Sawyer layout diversity: tests the layout-diversity explanation of weak grasping
        "dev": ("D", 300_000, 20),
        "test": ("T", 400_000, 100),          # 2x the test layouts: tighter intervals
    },
}
SPLITS = SPLIT_SETS["v1"]
# Held-out-combination Sawyer demos (low-data budgets) are taken from the FIRST k Sawyer
# training layouts, so budgets are nested: 5 ⊂ 20.
HELDOUT_BUDGETS = (0, 5, 20)


def manifest_paths(version: str = "v1"):
    """(train-episodes manifest, eval-layouts manifest) for a data version. v1 keeps its original file names."""
    suf = "" if version == "v1" else f"_{version}"
    return f"data/manifests/train_episodes{suf}.json", f"data/manifests/eval_layouts{suf}.json"


def layouts(split: str, n: int | None = None, version: str = "v1"):
    prefix, base, total = SPLIT_SETS[version][split]
    n = total if n is None else min(n, total)
    return [Layout.sample(f"{prefix}{i:03d}", base + i) for i in range(n)]


def seen_combos(heldout=HELDOUT_DEFAULT):
    return [c for c in COMBOS if c != tuple(heldout)]
