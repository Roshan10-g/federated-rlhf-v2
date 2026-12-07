import math

import pytest
import torch

from conftest import tiny_model, toy_pairs
from fedrlhf.config import make_config
from fedrlhf.evaluation import accuracy_from_scores, evaluate, length_baseline
from fedrlhf.model import bt_loss
from fedrlhf.training import train_plain


def test_bt_loss_is_ln2_when_scores_tie_and_small_when_right():
    assert bt_loss(torch.zeros(4), torch.zeros(4)).item() == pytest.approx(math.log(2))
    assert bt_loss(torch.full((4,), 10.0), torch.zeros(4)).item() < 1e-4


def test_set_trainable_freezes_lower_layers():
    m = tiny_model("top1")
    trainable = {n for n, p in m.named_parameters() if p.requires_grad}
    assert any(n.startswith("distilbert.transformer.layer.1.") for n in trainable)
    assert not any(n.startswith(("distilbert.transformer.layer.0.", "distilbert.embeddings")) for n in trainable)
    assert {"classifier.weight", "pre_classifier.weight"} <= trainable


def test_accuracy_counts_ties_as_half():
    assert accuracy_from_scores(torch.tensor([1.0, 0.0, 2.0]), torch.tensor([0.0, 1.0, 2.0])) == pytest.approx(0.5)


def test_length_baseline():
    pairs = [{"chosen": "long answer", "rejected": "x"}, {"chosen": "y", "rejected": "longer"}]
    assert length_baseline(pairs)["accuracy"] == 0.5


def test_plain_training_learns_a_separable_task(cfg):
    m = tiny_model("all")
    train_plain(m, toy_pairs(32), {**cfg, "lr": 3e-3}, epochs=5, seed=0)
    r = evaluate(m, toy_pairs(16))
    assert r["accuracy"] == 1.0 and r["n"] == 16


def test_config_rejects_unknown_keys():
    with pytest.raises(KeyError):
        make_config(overrides={"n_trian": 10})
