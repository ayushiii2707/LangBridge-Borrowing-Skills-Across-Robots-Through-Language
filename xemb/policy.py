"""Action head written from scratch in PyTorch.

Inputs : visual tokens (frozen backbone), instruction tokens (frozen backbone),
         proprioception (robot-specific adapter), embodiment ID.
Shared : token projections + transformer trunk.
Per-robot: proprio/action normalisation, state adapter, action head.
Output : CHUNK x 4 continuous actions (normalised); execute the first EXEC, then replan.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CHUNK = 8
EXEC = 4
N_EMB = 2  # 0 = Panda, 1 = Sawyer


class XEmbPolicy(nn.Module):
    def __init__(self, d=256, layers=4, heads=4, n_vis=16, feat_dim=960, prop_dim=9, act_dim=4, max_txt=32, dropout=0.1, text_mode="lm", head="regression"):
        super().__init__()
        self.cfg = dict(d=d, layers=layers, heads=heads, n_vis=n_vis, feat_dim=feat_dim, prop_dim=prop_dim, act_dim=act_dim, max_txt=max_txt, text_mode=text_mode, head=head)
        self.vis_proj = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, d))
        # text_mode "lm": frozen language-model token features. "id": a learned embedding of the instruction index
        # (blank = index 4); the table-lookup baseline that shows whether the language model is needed at all.
        self.text_mode = text_mode
        self.txt_proj = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, d))
        self.id_emb = nn.Embedding(5, d)
        self.state_adapters = nn.ModuleList([nn.Sequential(nn.Linear(prop_dim, d), nn.GELU(), nn.Linear(d, d)) for _ in range(N_EMB)])
        self.emb_token = nn.Embedding(N_EMB, d)
        self.queries = nn.Parameter(torch.randn(CHUNK, d) * 0.02)
        self.vis_pos = nn.Parameter(torch.randn(n_vis, d) * 0.02)
        self.txt_pos = nn.Parameter(torch.randn(max_txt, d) * 0.02)
        self.type_emb = nn.Embedding(5, d)  # txt, vis, state, emb, query
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True, activation="gelu")
        self.trunk = nn.TransformerEncoder(layer, layers)
        self.out_norm = nn.LayerNorm(d)
        self.action_heads = nn.ModuleList([nn.Linear(d, act_dim) for _ in range(N_EMB)])
        # head "flow": conditional flow matching as in pi0 (arXiv 2410.24164) / SmolVLA (arXiv 2506.01844). The same trunk and
        # per-robot output layers predict a velocity; each action query also carries its noisy action and the flow time.
        self.head = head
        if head == "flow":
            self.act_in = nn.Linear(act_dim, d)
            self.time_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        # per-robot normalisation stats (fit on training data only)
        self.register_buffer("prop_mean", torch.zeros(N_EMB, prop_dim)); self.register_buffer("prop_std", torch.ones(N_EMB, prop_dim))
        self.register_buffer("act_mean", torch.zeros(N_EMB, act_dim)); self.register_buffer("act_std", torch.ones(N_EMB, act_dim))

    def forward(self, vis, txt, txt_mask, prop, emb, txt_idx=None, noisy=None, t=None):
        B = vis.shape[0]
        prop_n = (prop - self.prop_mean[emb]) / self.prop_std[emb]
        st = torch.stack([self.state_adapters[e](prop_n) for e in range(N_EMB)], 1)[torch.arange(B), emb]
        if self.text_mode == "id":
            t_tok = self.id_emb(txt_idx)[:, None]
            txt_mask = torch.ones(B, 1, dtype=torch.bool, device=vis.device)
            L = 1
        else:
            t_tok = self.txt_proj(txt) + self.txt_pos[: txt.shape[1]]
            L = txt.shape[1]
        toks = [t_tok + self.type_emb.weight[0],
                self.vis_proj(vis) + self.vis_pos + self.type_emb.weight[1],
                (st + self.type_emb.weight[2])[:, None],
                (self.emb_token(emb) + self.type_emb.weight[3])[:, None]]
        q = (self.queries + self.type_emb.weight[4]).expand(B, -1, -1)
        if self.head == "flow":
            q = q + self.act_in(noisy) + self.time_mlp(self._time_features(t, q.shape[-1]))[:, None]
        toks += [q]
        x = torch.cat(toks, 1)
        pad = torch.cat([~txt_mask, torch.zeros(B, x.shape[1] - L, dtype=torch.bool, device=x.device)], 1)
        h = self.out_norm(self.trunk(x, src_key_padding_mask=pad)[:, -CHUNK:])
        out = torch.stack([hd(h) for hd in self.action_heads], 1)  # B, N_EMB, CHUNK, act
        return out[torch.arange(B), emb]  # normalised actions

    @staticmethod
    def _time_features(t, d):
        freq = torch.exp(-torch.arange(d // 2, device=t.device) * (np.log(10000.0) / (d // 2)))
        ang = t[:, None] * 1000.0 * freq
        return torch.cat([ang.sin(), ang.cos()], 1)

    def loss(self, batch, generator=None):
        """Training loss on a batch from xemb.data.Pool.batch. Regression: masked Huber. Flow: masked MSE on the velocity,
        x_t = t*noise + (1-t)*action, target noise - action, t ~ 0.999*Beta(1.5, 1)+0.001 (SmolVLA's settings)."""
        a = self.norm_actions(batch["target"], batch["emb"])
        cond = (batch["vis"], batch["txt"], batch["txt_mask"], batch["prop"], batch["emb"], batch["txt_idx"])
        if self.head != "flow":
            return masked_huber(self(*cond), a, batch["mask"])
        rng = generator if generator is not None else np.random.default_rng()
        noise = torch.from_numpy(rng.standard_normal(tuple(a.shape)).astype(np.float32)).to(a.device)
        t = torch.from_numpy((0.999 * rng.beta(1.5, 1.0, a.shape[0]) + 0.001).astype(np.float32)).to(a.device)
        x_t = t[:, None, None] * noise + (1 - t[:, None, None]) * a
        l = (self(*cond, noisy=x_t, t=t) - (noise - a)).square().mean(-1)
        return (l * batch["mask"]).sum() / batch["mask"].sum().clamp(min=1)

    @torch.no_grad()
    def predict(self, vis, txt, txt_mask, prop, emb, txt_idx=None, generator=None, n_steps=10):
        """Normalised action chunk for either head. Flow: n_steps Euler steps from t=1 (noise) to t=0 (actions)."""
        if self.head != "flow":
            return self(vis, txt, txt_mask, prop, emb, txt_idx)
        rng = generator if generator is not None else np.random.default_rng()
        x = torch.from_numpy(rng.standard_normal((vis.shape[0], CHUNK, self.cfg["act_dim"])).astype(np.float32)).to(vis.device)
        for k in range(n_steps):
            t = torch.full((vis.shape[0],), 1 - k / n_steps, device=vis.device)
            x = x - self(vis, txt, txt_mask, prop, emb, txt_idx, noisy=x, t=t) / n_steps
        return x

    def denorm(self, a_n, emb):
        return a_n * self.act_std[emb][:, None] + self.act_mean[emb][:, None]

    def norm_actions(self, a, emb):
        return (a - self.act_mean[emb][:, None]) / self.act_std[emb][:, None]


def load_policy_state(ckpt: dict, **overrides) -> "XEmbPolicy":
    """Build a policy from a checkpoint, ignoring config keys of removed options (old runs carry use_cnn / n_kp).
    A checkpoint that actually used the removed keypoint branch cannot be rebuilt and raises."""
    cfg = dict(ckpt["cfg"])
    if cfg.pop("use_cnn", False):
        raise ValueError("checkpoint used the removed keypoint-CNN branch; check out a commit before its removal")
    cfg.pop("n_kp", None)
    m = XEmbPolicy(**{**cfg, **overrides})
    missing, unexpected = m.load_state_dict(ckpt["state"], strict=False)
    if unexpected or any(not k.startswith("id_emb") for k in missing):   # id_emb did not exist in old checkpoints
        raise ValueError(f"checkpoint mismatch: missing {missing}, unexpected {unexpected}")
    return m


def masked_huber(pred, target, mask, delta=1.0):
    """pred/target (B,CHUNK,A); mask (B,CHUNK) 1 for valid steps. Padding contributes zero loss."""
    l = F.huber_loss(pred, target, reduction="none", delta=delta).mean(-1)
    return (l * mask).sum() / mask.sum().clamp(min=1)
