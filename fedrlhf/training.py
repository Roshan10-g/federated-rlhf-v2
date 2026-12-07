"""Normal mini-batch training, used by the centralized model and by each federated client."""
import random

import numpy as np
import torch
from tqdm.auto import tqdm

from .model import bt_loss, pair_scores
from .utils import USE_AMP


def train_plain(model, data, cfg, epochs, seed, desc="train"):
    """Train on tokenized pairs for `epochs` passes. Returns the mean training loss."""
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    rng = random.Random(seed)
    bs, losses = cfg["batch_size"], []
    for ep in range(epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        bar = tqdm(range(0, len(order), bs), desc=f"{desc} ep{ep + 1}", leave=False)
        for i in bar:
            r_c, r_r = pair_scores(model, [data[j] for j in order[i:i + bs]])
            loss = bt_loss(r_c, r_r)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"])
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
            bar.set_postfix(loss=f"{np.mean(losses[-50:]):.3f}")
    return float(np.mean(losses))
