"""Encode the instruction wordings of the language-robustness arm -> data/features*/text_para.pt.

Run once after the primary text.pt exists (python scripts/cache_features.py). Image features are
unaffected; this only needs the language model, so it takes seconds.
"""
import os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xemb.backbone import FrozenBackbone, FEAT_DIR, BLANK_INSTRUCTION  # noqa: E402
from xemb.language import TRAIN_PHRASINGS, TEST_PHRASINGS  # noqa: E402


def encode(bb, phr):
    texts, rows = [], []
    for i in range(4):
        rows.append(list(range(len(texts), len(texts) + len(phr[i]))))
        texts += phr[i]
    rows.append([len(texts)])  # blank
    texts.append(BLANK_INSTRUCTION)
    tok, mask = bb.encode_text(texts)
    return tok.half(), mask, rows, texts


def main():
    bb = FrozenBackbone()
    out = {}
    for split, phr in (("train", TRAIN_PHRASINGS), ("test", TEST_PHRASINGS)):
        tok, mask, rows, texts = encode(bb, phr)
        out.update({f"{split}_tokens": tok, f"{split}_mask": mask, f"{split}_rows": rows, f"{split}_texts": texts})
    torch.save(out, f"{FEAT_DIR}/text_para.pt")
    print("wrote", f"{FEAT_DIR}/text_para.pt")


if __name__ == "__main__":
    main()
