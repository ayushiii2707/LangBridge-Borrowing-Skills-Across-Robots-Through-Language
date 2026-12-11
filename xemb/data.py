"""In-memory frame pools built from cached features, with per-condition text labels."""
import json
import numpy as np
import torch

from .env import COMBOS
from .policy import CHUNK
from .backbone import FEAT_DIR
from . import interventions

BLANK = 4  # index of blank instruction in data/features/text.pt
# A condition is "<data>_<label intervention>": joint_* conditions add the Panda demonstrations and apply the
# named intervention (xemb/interventions.py) to their labels; sawyer_only* never see the Panda.
CONDITIONS = ["sawyer_only", "sawyer_only_matched", "joint_correct", "joint_shuffled", "joint_swap_dest",
              "joint_swap_color", "joint_blank", "vision_only"]
INTERVENTION = {"joint_correct": "correct", "joint_shuffled": "shuffled", "joint_swap_dest": "swap_dest",
                "joint_swap_color": "swap_color", "joint_blank": "blank", "vision_only": "blank"}


def combo_idx(e):
    return COMBOS.index((e["color"], e["tray"]))


def select_episodes(man, split_prefix, robot, combos=None):
    out = [e for e in man["episodes"] if e["robot"] == robot and e["layout_id"].startswith(split_prefix)]
    if combos is not None:
        out = [e for e in out if (e["color"], e["tray"]) in combos]
    return sorted(out, key=lambda e: e["path"])


class Pool:
    """Flattened frames of a set of episodes."""

    def __init__(self, eps, text_labels, emb):
        # Preallocate and fill in place: concatenating per-episode arrays would briefly hold two
        # copies of the (multi-GB) feature tensor, which does not fit comfortably in 8 GB.
        paths = [e["path"].replace("data/episodes", FEAT_DIR).replace(".npz", ".npy") for e in eps]
        lens = [np.load(p, mmap_mode="r").shape[0] for p in paths]
        N = int(sum(lens))
        shp = np.load(paths[0], mmap_mode="r").shape[1:]
        self.feats = torch.empty((N, *shp), dtype=torch.float16)
        prop, chunk, mask, txt, epi = [], [], [], [], []
        o = 0
        for k, (e, lab, p, T) in enumerate(zip(eps, text_labels, paths, lens)):
            self.feats[o:o + T] = torch.from_numpy(np.load(p))
            o += T
            z = np.load(e["path"])
            a, pr = z["actions"], z["proprio"]
            assert len(a) == T, (e["path"], len(a), T)
            ap = np.concatenate([a, np.zeros((CHUNK, a.shape[1]), a.dtype)])
            idx = np.arange(T)[:, None] + np.arange(CHUNK)[None]
            chunk.append(ap[idx]); mask.append((idx < T).astype(np.float32))
            prop.append(pr); txt.append(np.full(T, lab)); epi.append(np.full(T, k))
        self.prop = torch.from_numpy(np.concatenate(prop)).float()
        self.chunk = torch.from_numpy(np.concatenate(chunk)).float()
        self.mask = torch.from_numpy(np.concatenate(mask))
        self.txt = torch.from_numpy(np.concatenate(txt)).long()
        self.epi = np.concatenate(epi)
        self.emb = emb
        self.n_eps = len(eps)

    def __len__(self):
        return len(self.prop)

    def batch(self, idx, text_tok, text_mask, device):
        idx = torch.as_tensor(idx)
        t = self.txt[idx]
        return dict(txt_idx=t.to(device), vis=self.feats[idx].to(device).float(), txt=text_tok[t].to(device).float(), txt_mask=text_mask[t].to(device),
                    prop=self.prop[idx].to(device), emb=torch.full((len(idx),), self.emb, device=device, dtype=torch.long),
                    target=self.chunk[idx].to(device), mask=self.mask[idx].to(device))


def build_pools(condition, heldout, budget, manifest="data/manifests/train_episodes.json", n_panda_layouts=None, n_sawyer_layouts=None, shuffle_seed=12345):
    """n_panda_layouts: use only the first n Panda layouts (4 episodes each) for the dose-response study.
    n_sawyer_layouts: use only the first n Sawyer training layouts (layout-diversity study, H6)."""
    man = json.load(open(manifest))
    heldout = tuple(heldout)
    seen = [c for c in COMBOS if c != heldout]
    saw = select_episodes(man, "S", "Sawyer", seen)
    ho = select_episodes(man, "S", "Sawyer", [heldout])
    if n_sawyer_layouts is not None:
        keep_s = set(sorted({e["layout_id"] for e in saw + ho})[:n_sawyer_layouts])
        saw, ho = [e for e in saw if e["layout_id"] in keep_s], [e for e in ho if e["layout_id"] in keep_s]
    ho = sorted(ho, key=lambda e: e["layout_id"])[:budget]  # nested: first k Sawyer layouts
    saw_eps = saw + ho
    blank_all = condition == "vision_only"
    saw_lab = [BLANK if blank_all else combo_idx(e) for e in saw_eps]
    info = dict(condition=condition, heldout=list(heldout), budget=budget, n_sawyer_eps=len(saw_eps),
                sawyer_layouts=sorted({e["layout_id"] for e in saw_eps}))
    pools = dict(sawyer=Pool(saw_eps, saw_lab, emb=1))
    if condition in INTERVENTION:
        pan = select_episodes(man, "P", "Panda")
        if n_panda_layouts is not None:
            keep = sorted({e["layout_id"] for e in pan})[:n_panda_layouts]
            pan = [e for e in pan if e["layout_id"] in keep]
        lab, extra = interventions.apply(INTERVENTION[condition], [combo_idx(e) for e in pan], seed=shuffle_seed)
        info["shuffle_seed"] = shuffle_seed
        info.update({f"panda_label_{k}": v for k, v in extra.items()})
        info["panda_intervention"] = INTERVENTION[condition]
        pools["panda"] = Pool(pan, lab.tolist(), emb=0)
        info["n_panda_eps"] = len(pan)
    return pools, info
