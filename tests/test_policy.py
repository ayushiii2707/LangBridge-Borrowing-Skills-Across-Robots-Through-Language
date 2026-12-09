import pytest

torch = pytest.importorskip("torch")
from xemb.policy import XEmbPolicy, CHUNK, masked_huber  # noqa: E402


def batch(B=6, L=7, n_vis=9, feat=32):
    g = torch.Generator().manual_seed(0)
    return dict(vis=torch.randn(B, n_vis, feat, generator=g), txt=torch.randn(B, L, feat, generator=g),
                txt_mask=torch.ones(B, L, dtype=torch.bool), prop=torch.randn(B, 9, generator=g),
                emb=torch.tensor([0, 1, 0, 1, 0, 1]), txt_idx=torch.tensor([0, 1, 2, 3, 4, 1]))


def make(**kw):
    return XEmbPolicy(d=64, layers=1, heads=2, n_vis=9, feat_dim=32, dropout=0.0, **kw).eval()


def test_lm_mode_output_shape_and_text_sensitivity():
    m, b = make(), batch()
    out = m(b["vis"], b["txt"], b["txt_mask"], b["prop"], b["emb"])
    assert out.shape == (6, CHUNK, 4)
    out2 = m(b["vis"], b["txt"] * 0 + 1, b["txt_mask"], b["prop"], b["emb"])
    assert not torch.allclose(out, out2)


def test_id_mode_ignores_token_features_but_not_the_index():
    m, b = make(text_mode="id"), batch()
    base = m(b["vis"], b["txt"], b["txt_mask"], b["prop"], b["emb"], b["txt_idx"])
    same = m(b["vis"], b["txt"] * 0, b["txt_mask"], b["prop"], b["emb"], b["txt_idx"])
    other = m(b["vis"], b["txt"], b["txt_mask"], b["prop"], b["emb"], (b["txt_idx"] + 1) % 5)
    assert torch.allclose(base, same, atol=1e-6)
    assert not torch.allclose(base, other)


def test_old_checkpoint_config_without_text_mode_still_loads():
    m = make()
    cfg = dict(m.cfg); cfg.pop("text_mode")
    m2 = XEmbPolicy(**cfg, dropout=0.0)
    m2.load_state_dict(m.state_dict())
    assert m2.text_mode == "lm"


def test_only_the_acting_robot_head_gets_gradient():
    m = make().train(); b = batch()
    b["emb"] = torch.ones(6, dtype=torch.long)
    out = m(b["vis"], b["txt"], b["txt_mask"], b["prop"], b["emb"])
    masked_huber(out, torch.zeros_like(out), torch.ones(6, CHUNK)).backward()
    assert m.action_heads[1].weight.grad.abs().sum() > 0
    assert m.action_heads[0].weight.grad is None or m.action_heads[0].weight.grad.abs().sum() == 0
