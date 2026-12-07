"""Shared test helpers: a fake tokenizer and a tiny DistilBERT, so the tests need no downloads."""
import os
import sys

import pytest
import torch
from transformers import DistilBertConfig, DistilBertForSequenceClassification

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fedrlhf.config import make_config  # noqa: E402
from fedrlhf.model import set_trainable  # noqa: E402

PAD, CLS, SEP = 0, 1, 2


class FakeTokenizer:
    """Each word becomes one id (10 + word length), enough to test encoding logic."""
    pad_token_id, cls_token_id, sep_token_id = PAD, CLS, SEP

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [[10 + len(w) for w in t.split()] for t in texts]}


@pytest.fixture
def tok():
    return FakeTokenizer()


@pytest.fixture
def cfg():
    return make_config(smoke=True, overrides={"max_len": 16, "max_prompt_tokens": 5, "batch_size": 4,
                                              "dp_batch": 4, "trainable": "top1"})


def tiny_model(trainable="top1"):
    torch.manual_seed(0)
    config = DistilBertConfig(vocab_size=40, dim=32, n_layers=2, n_heads=2, hidden_dim=64,
                              max_position_embeddings=32, num_labels=1, pad_token_id=PAD)
    return set_trainable(DistilBertForSequenceClassification(config), trainable)


def toy_pairs(n=32):
    """Separable toy data: the chosen answer always contains token 5, the rejected one token 6."""
    return [{"c": [CLS, 7 + i % 3, SEP, 5, 5, SEP], "r": [CLS, 7 + i % 3, SEP, 6, 6, SEP]} for i in range(n)]
