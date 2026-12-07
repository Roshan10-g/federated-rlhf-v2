import pytest
import torch

from conftest import tiny_model, toy_pairs
from fedrlhf.privacy import clip_factor, epsilon_for, privatize, train_dp


def test_clip_factor_only_shrinks_large_gradients():
    assert clip_factor(0.5, clip=1.0) == 1.0
    assert clip_factor(4.0, clip=1.0) == pytest.approx(0.25, rel=1e-4)


def test_privatize_without_noise_is_the_mean():
    g = [torch.full((3,), 8.0)]
    assert torch.allclose(privatize(g, sigma=0.0, clip=1.0, expected_batch=4)[0], torch.full((3,), 2.0))


def test_privatize_noise_has_std_sigma_times_clip():
    gen = torch.Generator().manual_seed(0)
    out = privatize([torch.zeros(200_000)], sigma=1.5, clip=2.0, expected_batch=1, generator=gen)[0]
    assert out.std().item() == pytest.approx(3.0, rel=0.02)


def test_more_noise_means_smaller_epsilon(cfg):
    cfg = {**cfg, "dp_batch": 32, "rounds": 3, "local_epochs": 1, "dp_delta": 1e-4}
    eps = [epsilon_for(s, 1000, cfg) for s in (0.6, 1.0, 1.5)]
    assert eps[0] > eps[1] > eps[2] > 0
    assert eps[1] == pytest.approx(2.15, abs=0.05)     # the value quoted in the README


def test_more_rounds_spend_more_privacy(cfg):
    cfg = {**cfg, "dp_batch": 32, "local_epochs": 1, "dp_delta": 1e-4}
    assert epsilon_for(1.0, 1000, {**cfg, "rounds": 6}) > epsilon_for(1.0, 1000, {**cfg, "rounds": 3})


def test_train_dp_updates_only_trainable_weights(cfg):
    m = tiny_model("top1")
    before = {k: v.clone() for k, v in m.state_dict().items()}
    loss, steps, skipped = train_dp(m, toy_pairs(16), {**cfg, "local_epochs": 1}, sigma=1.0, seed=0)
    after = m.state_dict()
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    trainable = {n for n, p in m.named_parameters() if p.requires_grad}
    assert changed and changed <= trainable
    assert steps == 4 and skipped == 0 and loss == loss   # 16 pairs / batch 4; loss not NaN
