"""Differential privacy for each client's local training: DP-SGD.

Every step:
  1. Poisson-sample a batch: each pair joins independently with probability q = dp_batch / n.
  2. Compute the gradient of each pair on its own and clip it to L2 norm `dp_clip`.
  3. Sum the clipped gradients and add Gaussian noise N(0, (sigma * dp_clip)^2).
  4. Divide by the expected batch size and take an optimizer step.

So no single person's feedback can move the model by more than `dp_clip`, and the noise hides
whether it was there at all. Opacus's RDP accountant turns (sigma, q, steps) into epsilon.

Why not clip each client's whole update and add noise at the server? With only 5 clients the
noise must cover one entire client; spread over millions of weights it buries the signal unless
it is so small that epsilon means nothing. DP-SGD protects each preference record instead.
"""
import numpy as np
import torch
from tqdm.auto import tqdm

from .model import bt_loss, pair_scores

LOSS_SCALE = 1024.0   # static fp16 loss scale for per-pair gradients


def clip_factor(norm, clip):
    """Multiplier that brings a gradient of L2 norm `norm` down to at most `clip`."""
    return min(1.0, clip / (norm + 1e-6))


def privatize(summed_grads, sigma, clip, expected_batch, generator=None):
    """Add Gaussian noise to the summed clipped gradients and average over the expected batch size."""
    out = []
    for s in summed_grads:
        noise = torch.normal(0.0, sigma * clip, size=s.shape, device=s.device, generator=generator)
        out.append((s + noise) / expected_batch)
    return out


def dp_steps(n, cfg):
    """Optimizer steps per local training call."""
    return max(1, round(cfg["local_epochs"] * n / cfg["dp_batch"]))


def train_dp(model, data, cfg, sigma, seed, desc="dp"):
    """One client's local DP-SGD training. Returns (mean loss, steps, skipped pairs)."""
    model.train()
    device = next(model.parameters()).device
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["dp_lr"], weight_decay=0.0)
    n, B, C = len(data), cfg["dp_batch"], cfg["dp_clip"]
    q, steps = B / n, dp_steps(n, cfg)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    losses, skipped = [], 0
    for _ in tqdm(range(steps), desc=desc, leave=False):
        summed = [torch.zeros_like(p) for p in params]
        for j in np.nonzero(rng.random(n) < q)[0]:
            r_c, r_r = pair_scores(model, [data[j]])
            loss = bt_loss(r_c, r_r)
            grads = [g.float() / LOSS_SCALE for g in torch.autograd.grad(loss * LOSS_SCALE, params)]
            norm = torch.sqrt(sum(g.pow(2).sum() for g in grads))
            if not torch.isfinite(norm):
                skipped += 1      # counts as a zero gradient: sensitivity is still <= C
                continue
            f = clip_factor(norm.item(), C)
            for s, g in zip(summed, grads):
                s.add_(g, alpha=f)
            losses.append(loss.item())
        for p, g in zip(params, privatize(summed, sigma, C, B, gen)):
            p.grad = g
        opt.step()
        opt.zero_grad(set_to_none=True)
    return (float(np.mean(losses)) if losses else float("nan")), steps, skipped


def epsilon_for(sigma, n_client, cfg):
    """Privacy budget epsilon for one client after all rounds (Opacus RDP accountant)."""
    from opacus.accountants import RDPAccountant
    acc = RDPAccountant()
    acc.history = [(sigma, cfg["dp_batch"] / n_client, cfg["rounds"] * dp_steps(n_client, cfg))]
    return acc.get_epsilon(delta=cfg["dp_delta"])
