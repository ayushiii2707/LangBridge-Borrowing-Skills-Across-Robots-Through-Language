"""Instruction wordings.

The primary sweep uses exactly one string per instruction (`env.instruction_text`). That makes the
language channel a four-way categorical label, so a learned embedding table would do the same job
as a frozen language model. To test whether a pretrained language model is actually needed, the
language-robustness arm trains on TRAIN_PHRASINGS and tests on TEST_PHRASINGS, wordings that
were never seen in training. A table lookup cannot handle an unseen wording; a language model can.
"""
from __future__ import annotations

from .tasks import COMBOS

_NOUN = {"left": ("left", "left-hand"), "right": ("right", "right-hand")}


def _templates(color, tray):
    l = _NOUN[tray][0]
    return {
        "train": [
            f"Put the {color} cube in the {l} tray.",
            f"Place the {color} cube into the {l} tray.",
            f"Move the {color} block to the {l} tray.",
            f"Pick up the {color} cube and drop it in the {l} tray.",
            f"The {color} cube goes in the tray on the {l}.",
        ],
        "test": [
            f"Take the {color} cube and set it down in the {l}-hand tray.",
            f"Get the {color} block into the tray on the {l} side.",
        ],
    }


PHRASINGS = {i: _templates(c, t) for i, (c, t) in enumerate(COMBOS)}
TRAIN_PHRASINGS = {i: v["train"] for i, v in PHRASINGS.items()}
TEST_PHRASINGS = {i: v["test"] for i, v in PHRASINGS.items()}


def flat(split):
    """Flat list of (instruction_idx, text) for 'train' or 'test' wordings, ordered by idx."""
    src = TRAIN_PHRASINGS if split == "train" else TEST_PHRASINGS
    return [(i, t) for i, ts in src.items() for t in ts]
