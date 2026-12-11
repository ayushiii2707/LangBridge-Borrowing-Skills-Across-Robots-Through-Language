"""The published methods added on top of the original pipeline, plus the loading of committed checkpoints."""
import importlib.util, pathlib

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).parents[1]
from xemb.ensemble import TemporalEnsembler
from xemb.policy import CHUNK, XEmbPolicy, load_policy_state
from xemb.safety import SPECS, score

spec = importlib.util.spec_from_file_location("an", ROOT / "scripts" / "analyze.py")
an = importlib.util.module_from_spec(spec); spec.loader.exec_module(an)


def batch(n=4):
    return dict(vis=torch.randn(n, 9, 32), txt=torch.randn(n, 5, 32), txt_mask=torch.ones(n, 5, dtype=torch.bool), prop=torch.randn(n, 9),
                emb=torch.tensor([0, 1] * (n // 2)), txt_idx=torch.zeros(n, dtype=torch.long), target=torch.randn(n, CHUNK, 4), mask=torch.ones(n, CHUNK))


def small(**kw):
    return XEmbPolicy(d=64, layers=1, heads=2, n_vis=9, feat_dim=32, dropout=0.0, **kw).eval()


def test_flow_head_trains_and_samples_reproducibly():
    m, b = small(head="flow"), batch()
    loss = m.loss(b, generator=np.random.default_rng(0)); loss.backward()
    assert torch.isfinite(loss) and m.act_in.weight.grad.abs().sum() > 0
    args = [b[k] for k in ("vis", "txt", "txt_mask", "prop", "emb", "txt_idx")]
    x, y = (m.predict(*args, generator=np.random.default_rng(1)) for _ in range(2))
    assert x.shape == (4, CHUNK, 4) and torch.equal(x, y)


def test_regression_head_is_unchanged_by_the_option():
    m, b = small(), batch()
    args = [b[k] for k in ("vis", "txt", "txt_mask", "prop", "emb", "txt_idx")]
    with torch.no_grad():
        direct = m(*args)
    assert torch.equal(m.predict(*args), direct) and not any(k.startswith(("act_in", "time_mlp")) for k in m.state_dict())


def test_temporal_ensemble_weights_the_oldest_prediction_most():
    e = TemporalEnsembler(m=1.0)
    assert e.step(np.zeros((3, 1)))[0] == 0
    w = np.exp(-np.arange(2)); w /= w.sum()
    assert e.step(np.ones((3, 1)))[0] == pytest.approx(w[1])      # index 0 (the old chunk, all zeros) gets the larger weight
    e.step(np.ones((3, 1))); e.step(np.ones((3, 1)))
    assert len(e.chunks) == 3                                     # expired chunks are dropped


def test_safety_scoring_follows_published_thresholds():
    zero = {s[0]: 0.0 for s in SPECS.values()}
    assert score(zero, True) == dict(safe=True, sbu=False, vsi=0.0, violated=[], peaks=zero)
    r = score({**zero, "contact_force": 300.0}, True)             # halfway from 200 N to the 400 N severe anchor
    assert r["sbu"] and not r["safe"] and r["vsi"] == 0.5
    assert score({**zero, "self_contacts": 1.0}, False)["vsi"] == 1.0
    assert score({**zero, "bystander_disp": 0.03}, False)["violated"] == ["non_target_max_disp_5mm"]


def test_holm_and_iqm():
    assert np.allclose(an.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    m, lo, hi = an.iqm_ci([0, 10, 10, 100], np.random.default_rng(0), nb=200)
    assert m == 10 and lo <= m <= hi


def test_success_after_grasp_ignores_rollouts_that_never_grasped():
    rows = [dict(is_heldout=True, success=True, no_grasp=False), dict(is_heldout=True, success=False, no_grasp=False),
            dict(is_heldout=True, success=False, no_grasp=True)]
    assert an.grasped_target(rows) == (1, 2)


@pytest.mark.parametrize("path", sorted((ROOT / "checkpoints").glob("*_best.pt")), ids=lambda p: p.name)
def test_committed_checkpoints_load(path):
    load_policy_state(torch.load(path, map_location="cpu"))


def test_flow_sampler_recovers_actions_it_overfits():
    """Guards the sign and direction of the flow convention: after fitting one batch, sampling must return its actions."""
    torch.manual_seed(0)
    m, b = small(head="flow"), batch()
    b["target"] = b["target"].clamp(-1, 1)
    opt, rng = torch.optim.Adam(m.parameters(), lr=3e-3), np.random.default_rng(0)
    for _ in range(600):
        loss = m.loss(b, generator=rng)
        opt.zero_grad(); loss.backward(); opt.step()
    x = m.predict(*[b[k] for k in ("vis", "txt", "txt_mask", "prop", "emb", "txt_idx")], generator=np.random.default_rng(1))
    err = float((x - b["target"]).abs().mean())
    print(f"flow overfit mean abs error {err:.3f}")
    assert err < 0.15 and err < 0.4 * float(b["target"].abs().mean())
