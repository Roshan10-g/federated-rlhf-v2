"""The reward model: DistilBERT with a 1-number output, a score for one (prompt, answer).

Training uses the Bradley-Terry loss  -log sigmoid(score_chosen - score_rejected).
"""
import os

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from .encoding import encode_many, pad
from .utils import DEVICE, USE_AMP


def set_trainable(model, spec):
    """spec 'all' trains everything; 'topK' trains the last K transformer blocks + the reward head."""
    n_layers = model.config.n_layers
    k = n_layers if spec == "all" else int(spec.replace("top", ""))
    top = tuple(f"distilbert.transformer.layer.{i}." for i in range(n_layers - k, n_layers))
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith(top) or name.startswith(("pre_classifier", "classifier"))
    return model


def build_model(cfg, pad_id, device=DEVICE):
    model = AutoModelForSequenceClassification.from_pretrained(cfg["base_model"], num_labels=1)
    model.config.pad_token_id = pad_id
    return set_trainable(model, cfg["trainable"]).to(device)


def count_params(model):
    """(trainable, total) parameter counts."""
    return (sum(p.numel() for p in model.parameters() if p.requires_grad),
            sum(p.numel() for p in model.parameters()))


def pair_scores(model, batch):
    """One forward pass over chosen+rejected stacked together; returns (r_chosen, r_rejected)."""
    device = next(model.parameters()).device
    ids, mask = pad([b["c"] for b in batch] + [b["r"] for b in batch], model.config.pad_token_id, device)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_AMP and device.type == "cuda"):
        s = model(input_ids=ids, attention_mask=mask).logits.squeeze(-1).float()
    return s[:len(batch)], s[len(batch):]


def bt_loss(r_chosen, r_rejected):
    """Bradley-Terry pairwise loss."""
    return -F.logsigmoid(r_chosen - r_rejected).mean()


# ---- loading saved models (used by the demo app) ---------------------------

def load_tokenizer(artifacts_dir):
    return AutoTokenizer.from_pretrained(os.path.join(artifacts_dir, "base"))


def load_reward_model(artifacts_dir, name, device=DEVICE):
    """Rebuild a saved reward model from base/config.json + <name>.pt (fp16 weights)."""
    config = AutoConfig.from_pretrained(os.path.join(artifacts_dir, "base"))
    model = AutoModelForSequenceClassification.from_config(config)
    state = torch.load(os.path.join(artifacts_dir, f"{name}.pt"), map_location="cpu")
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    return model.to(device).eval()


@torch.no_grad()
def score_answers(model, tok, prompt, answers, cfg):
    """Reward score for each answer to one prompt."""
    seqs = encode_many(tok, [prompt] * len(answers), answers, cfg["max_len"], cfg["max_prompt_tokens"])
    ids, mask = pad(seqs, tok.pad_token_id, next(model.parameters()).device)
    return model(input_ids=ids, attention_mask=mask).logits.squeeze(-1).float().tolist()
