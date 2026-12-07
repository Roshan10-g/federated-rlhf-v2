"""Pairwise accuracy: the share of pairs where the chosen answer gets the higher score.

50% is a coin flip. Ties count as half. `ci95` is the 95% margin of error.
"""
import torch

from .model import bt_loss, pair_scores
from .utils import ci95


def accuracy_from_scores(r_chosen, r_rejected):
    return ((r_chosen > r_rejected).float() + 0.5 * (r_chosen == r_rejected).float()).mean().item()


@torch.no_grad()
def evaluate(model, data, batch_size=64):
    model.eval()
    rc, rr = [], []
    for i in range(0, len(data), batch_size):
        c, r = pair_scores(model, data[i:i + batch_size])
        rc.append(c.cpu())
        rr.append(r.cpu())
    rc, rr = torch.cat(rc), torch.cat(rr)
    acc = accuracy_from_scores(rc, rr)
    return {"accuracy": round(acc, 4), "ci95": round(ci95(acc, len(data)), 4),
            "loss": round(bt_loss(rc, rr).item(), 4), "n": len(data)}


def length_baseline(pairs):
    """Reference rule with no learning at all: always pick the longer answer."""
    wins = [1.0 if len(p["chosen"]) > len(p["rejected"]) else 0.5 if len(p["chosen"]) == len(p["rejected"]) else 0.0
            for p in pairs]
    acc = sum(wins) / len(wins)
    return {"accuracy": round(acc, 4), "ci95": round(ci95(acc, len(pairs)), 4), "n": len(pairs)}
