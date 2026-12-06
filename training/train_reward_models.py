# %% [markdown]
# # Federated RLHF v2: training 3 reward models
#
# This notebook trains three DistilBERT reward models on UltraFeedback preference pairs
# and measures how well each one picks the better answer:
#
# | Model | How it is trained | Raw feedback leaves the user? |
# |---|---|---|
# | `centralized` | all pairs pooled on one server | yes (baseline) |
# | `federated` | 5 clients train locally, server averages them (FedAvg) | no |
# | `federated_dp` | same, plus differential privacy inside each client (DP-SGD) | no, and each update is noised |
#
# **Runtime:** Colab with a T4 GPU (Runtime → Change runtime type → T4 GPU). About 40 minutes in total.
#
# **Output:** `artifacts.zip` with `centralized.pt`, `federated.pt`, `federated_dp.pt`, the tokenizer,
# `results.json` and two plots. The desktop UI loads these files.

# %%
# Setup: packages, imports, device
import os, sys, json, time, math, copy, random, shutil, subprocess

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets", "opacus"], check=True)

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers.utils import logging as hf_logging
from opacus.accountants import RDPAccountant
from tqdm.auto import tqdm

hf_logging.set_verbosity_error()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP = DEVICE == "cuda"
print("device:", DEVICE, "|", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "no GPU")

# %% [markdown]
# ## Config
# Every number used below lives here. `SMOKE=1` (environment variable) shrinks everything
# so the whole notebook runs in a few minutes on a laptop CPU, as a code check only.

# %%
CFG = dict(
    seed=42,
    dataset="HuggingFaceH4/ultrafeedback_binarized",
    base_model="distilbert-base-uncased",
    # data
    n_train=5000, n_val=500, n_test=1000, n_clients=5,
    min_margin=1.0,          # keep pairs where the chosen answer scored >= 1 point higher
    max_len=384,             # tokens per (prompt, answer) input
    max_prompt_tokens=128,   # prompt is cut to this; the answer gets the rest
    # which weights train (same for all 3 models, so the comparison is fair)
    trainable="top2",        # "top2" = last 2 transformer blocks + reward head; "all" = everything
    # normal training (centralized and federated)
    batch_size=16, lr=3e-5, weight_decay=0.01, max_grad_norm=1.0,
    central_epochs=3,        # = rounds * local_epochs, so every model sees the data 3 times
    rounds=3, local_epochs=1,
    # differential privacy (DP-SGD inside each client)
    dp_noise_levels=[0.6, 1.0, 1.5],  # noise multiplier sigma; higher = more private, noisier
    dp_clip=1.0,             # each pair's gradient is clipped to this L2 norm
    dp_batch=32,             # expected batch size (Poisson sampling)
    dp_lr=1e-4,
    dp_delta=1e-4,           # < 1 / (pairs per client)
    dp_max_epsilon=8.0,      # pick the most accurate noise level with epsilon <= this
    out_dir="artifacts",
)

SMOKE = os.environ.get("SMOKE") == "1"
if SMOKE:
    CFG.update(n_train=40, n_val=16, n_test=24, max_len=128, max_prompt_tokens=48,
               batch_size=8, central_epochs=1, rounds=2, dp_noise_levels=[0.6, 1.5],
               dp_batch=4, out_dir="artifacts_smoke")
if os.environ.get("CFG_OVERRIDES"):   # e.g. CFG_OVERRIDES='{"n_train": 1000}'
    CFG.update(json.loads(os.environ["CFG_OVERRIDES"]))
print(json.dumps(CFG, indent=1))


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


set_seed(CFG["seed"])
OUT = CFG["out_dir"]
os.makedirs(OUT, exist_ok=True)
TIMINGS = {}

# %% [markdown]
# ## Step 1. Prepare the data
# UltraFeedback rows hold a prompt, a `chosen` answer and a `rejected` answer, each scored by GPT-4.
# Cleaning: drop empty or identical answers, drop pairs whose scores differ by less than
# `min_margin` (ties and near-ties are mostly noise), and drop duplicate prompts.
# The test set comes from the official `test_prefs` split; train and validation come from
# `train_prefs`, and any prompt seen in test is excluded from training.

# %%
t0 = time.time()


def last_assistant(msgs):
    for m in reversed(msgs or []):
        if m.get("role") == "assistant":
            return (m.get("content") or "").strip()
    return ""


def clean_row(r):
    prompt = (r.get("prompt") or "").strip()
    ch, rj = last_assistant(r.get("chosen")), last_assistant(r.get("rejected"))
    if not prompt or not ch or not rj or ch == rj:
        return None
    margin = float(r["score_chosen"]) - float(r["score_rejected"])
    if margin < CFG["min_margin"]:
        return None
    return {"id": r["prompt_id"], "prompt": prompt, "chosen": ch, "rejected": rj, "margin": margin}


def collect(split, n, exclude_ids=frozenset()):
    if CFG.get("streaming", SMOKE):   # stream rows instead of downloading the whole split
        ds = load_dataset(CFG["dataset"], split=split, streaming=True).shuffle(seed=CFG["seed"], buffer_size=3000)
    else:
        ds = load_dataset(CFG["dataset"], split=split).shuffle(seed=CFG["seed"])
    out, seen, scanned, dropped = [], set(exclude_ids), 0, 0
    for r in ds:
        scanned += 1
        p = clean_row(r)
        if p is None or p["id"] in seen:
            dropped += 1
            continue
        seen.add(p["id"])
        out.append(p)
        if len(out) >= n:
            break
    if len(out) < n:
        raise RuntimeError(f"{split}: only {len(out)} clean pairs, need {n}")
    return out, {"scanned": scanned, "dropped": dropped}


test_pairs, test_stats = collect("test_prefs", CFG["n_test"])
pool, train_stats = collect("train_prefs", CFG["n_train"] + CFG["n_val"], {p["id"] for p in test_pairs})
val_pairs, train_pairs = pool[:CFG["n_val"]], pool[CFG["n_val"]:]

# IID split into client shards: every client gets a random, equal-sized slice
rng = random.Random(CFG["seed"])
idx = list(range(len(train_pairs)))
rng.shuffle(idx)
shards = [[train_pairs[i] for i in idx[c::CFG["n_clients"]]] for c in range(CFG["n_clients"])]

DATA_INFO = {
    "train": len(train_pairs), "val": len(val_pairs), "test": len(test_pairs),
    "client_sizes": [len(s) for s in shards],
    "test_split_scan": test_stats, "train_split_scan": train_stats,
    "mean_margin_test": round(float(np.mean([p["margin"] for p in test_pairs])), 3),
}
TIMINGS["data"] = round(time.time() - t0, 1)
print(json.dumps(DATA_INFO, indent=1))
ex = train_pairs[0]
print("\nExample pair\nPROMPT:", ex["prompt"][:200], "\nCHOSEN:", ex["chosen"][:200], "\nREJECTED:", ex["rejected"][:200])

# %% [markdown]
# ## Step 2. Tokenize
# Each input is `[CLS] prompt [SEP] answer [SEP]`. The prompt is cut to `max_prompt_tokens`
# and the answer fills the rest of `max_len`. The UI must encode answers exactly the same way,
# so this function is copied there.

# %%
tok = AutoTokenizer.from_pretrained(CFG["base_model"])


def encode_many(prompts, answers):
    P = tok(prompts, add_special_tokens=False)["input_ids"]
    A = tok(answers, add_special_tokens=False)["input_ids"]
    out = []
    for p, a in zip(P, A):
        p = p[:CFG["max_prompt_tokens"]]
        a = a[:CFG["max_len"] - len(p) - 3]
        out.append([tok.cls_token_id] + p + [tok.sep_token_id] + a + [tok.sep_token_id])
    return out


def tokenize_pairs(pairs):
    pr = [p["prompt"] for p in pairs]
    ch = encode_many(pr, [p["chosen"] for p in pairs])
    rj = encode_many(pr, [p["rejected"] for p in pairs])
    return [{"c": c, "r": r} for c, r in zip(ch, rj)]


T_train = [tokenize_pairs(s) for s in shards]          # per-client
T_all_train = [x for s in T_train for x in s]          # pooled, for the centralized model
T_val, T_test = tokenize_pairs(val_pairs), tokenize_pairs(test_pairs)
lens = [len(x["c"]) for x in T_all_train] + [len(x["r"]) for x in T_all_train]
print(f"tokens per input: median {int(np.median(lens))}, max {max(lens)}, "
      f"{np.mean([l >= CFG['max_len'] for l in lens]) * 100:.1f}% hit the {CFG['max_len']} cap")

# %% [markdown]
# ## Step 3. Model, loss and evaluation
# A reward model is DistilBERT with a 1-number output: a score for one (prompt, answer).
# Training uses the Bradley-Terry loss `-log sigmoid(score_chosen - score_rejected)`.
# **Accuracy** = share of test pairs where the chosen answer gets the higher score (50% = coin flip).
#
# All three models start from the *same* initial weights (`INIT_STATE`), so differences come
# only from how they were trained.

# %%
def build_model():
    m = AutoModelForSequenceClassification.from_pretrained(CFG["base_model"], num_labels=1)
    m.config.pad_token_id = tok.pad_token_id
    n_layers = m.config.n_layers
    for name, p in m.named_parameters():
        if CFG["trainable"] == "all":
            p.requires_grad = True
        else:
            k = int(CFG["trainable"].replace("top", ""))
            top = any(name.startswith(f"distilbert.transformer.layer.{i}.") for i in range(n_layers - k, n_layers))
            p.requires_grad = top or name.startswith(("pre_classifier", "classifier"))
    return m.to(DEVICE)


set_seed(CFG["seed"])
MODEL = build_model()
INIT_STATE = {k: v.detach().cpu().clone() for k, v in MODEL.state_dict().items()}
TRAINABLE = [n for n, p in MODEL.named_parameters() if p.requires_grad]
n_train_params = sum(p.numel() for p in MODEL.parameters() if p.requires_grad)
n_all_params = sum(p.numel() for p in MODEL.parameters())
print(f"trainable params: {n_train_params / 1e6:.1f}M of {n_all_params / 1e6:.1f}M")


def pad(seqs):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    return ids.to(DEVICE), mask.to(DEVICE)


def pair_scores(model, batch):
    """One forward pass over chosen+rejected stacked together; returns (r_chosen, r_rejected)."""
    ids, mask = pad([b["c"] for b in batch] + [b["r"] for b in batch])
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_AMP):
        s = model(input_ids=ids, attention_mask=mask).logits.squeeze(-1).float()
    return s[:len(batch)], s[len(batch):]


def bt_loss(rc, rr):
    return -F.logsigmoid(rc - rr).mean()


@torch.no_grad()
def evaluate(model, data, bs=64):
    model.eval()
    rcs, rrs = [], []
    for i in range(0, len(data), bs):
        rc, rr = pair_scores(model, data[i:i + bs])
        rcs.append(rc.cpu()); rrs.append(rr.cpu())
    rc, rr = torch.cat(rcs), torch.cat(rrs)
    acc = ((rc > rr).float() + 0.5 * (rc == rr).float()).mean().item()
    return {"accuracy": round(acc, 4),
            "ci95": round(1.96 * math.sqrt(acc * (1 - acc) / len(data)), 4),
            "loss": round(bt_loss(rc, rr).item(), 4), "n": len(data)}


def length_baseline(pairs):
    """Sanity baseline with no learning at all: always pick the longer answer."""
    w = [1.0 if len(p["chosen"]) > len(p["rejected"]) else 0.5 if len(p["chosen"]) == len(p["rejected"]) else 0.0
         for p in pairs]
    acc = float(np.mean(w))
    return {"accuracy": round(acc, 4), "ci95": round(1.96 * math.sqrt(acc * (1 - acc) / len(pairs)), 4), "n": len(pairs)}


def load(state):
    MODEL.load_state_dict(state)
    return MODEL


RESULTS = {"untrained": evaluate(load(INIT_STATE), T_test), "longer_answer": length_baseline(test_pairs)}
print("untrained model test accuracy:", RESULTS["untrained"])
print("'pick the longer answer' baseline:", RESULTS["longer_answer"])

# %% [markdown]
# ## Step 4. Training loops
# * `train_plain`: normal mini-batch training (used by centralized and by each federated client).
# * `train_dp`: **DP-SGD**. Each step samples pairs at random (Poisson sampling), computes the gradient of
#   *each pair on its own*, clips it to norm `dp_clip`, adds Gaussian noise of size `sigma * dp_clip`, and only
#   then updates the model. So no single user's feedback can move the model by much, and the
#   Opacus RDP accountant turns that into a privacy budget epsilon.
# * `fedavg`: the server's job. It averages the clients' weights, weighted by how many pairs each client has.
#   Only the trainable weights are sent, never the data.

# %%
def trainable_state(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def train_plain(model, data, epochs, seed, desc):
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    rng = random.Random(seed)
    losses = []
    for ep in range(epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        bar = tqdm(range(0, len(order), CFG["batch_size"]), desc=f"{desc} ep{ep + 1}", leave=False)
        for i in bar:
            batch = [data[j] for j in order[i:i + CFG["batch_size"]]]
            rc, rr = pair_scores(model, batch)
            loss = bt_loss(rc, rr)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, CFG["max_grad_norm"])
            scaler.step(opt); scaler.update()
            losses.append(loss.item())
            bar.set_postfix(loss=f"{np.mean(losses[-50:]):.3f}")
    return float(np.mean(losses))


LOSS_SCALE = 1024.0   # static fp16 loss scale for per-pair gradients


def train_dp(model, data, epochs, sigma, seed, desc):
    """DP-SGD with Poisson sampling, per-pair clipping and Gaussian noise. Returns (mean loss, steps, skipped)."""
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=CFG["dp_lr"], weight_decay=0.0)
    n, B, C = len(data), CFG["dp_batch"], CFG["dp_clip"]
    q = B / n
    steps = max(1, round(epochs * n / B))
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    losses, skipped = [], 0
    for _ in tqdm(range(steps), desc=desc, leave=False):
        picked = np.nonzero(rng.random(n) < q)[0]
        summed = [torch.zeros_like(p) for p in params]
        for j in picked:
            rc, rr = pair_scores(model, [data[j]])
            loss = bt_loss(rc, rr)
            grads = torch.autograd.grad(loss * LOSS_SCALE, params)
            grads = [g.float() / LOSS_SCALE for g in grads]
            norm = torch.sqrt(sum(g.pow(2).sum() for g in grads))
            if not torch.isfinite(norm):
                skipped += 1          # counts as a zero gradient: sensitivity is still <= C
                continue
            factor = min(1.0, C / (norm.item() + 1e-6))
            for s, g in zip(summed, grads):
                s.add_(g, alpha=factor)
            losses.append(loss.item())
        for p, s in zip(params, summed):
            noise = torch.normal(0.0, sigma * C, size=s.shape, device=DEVICE, generator=gen)
            p.grad = (s + noise) / B          # divide by the *expected* batch size
        opt.step()
        opt.zero_grad(set_to_none=True)
    return float(np.mean(losses)) if losses else float("nan"), steps, skipped


def fedavg(updates):
    """updates: list of (trainable_state, n_pairs). Returns the weighted average."""
    total = sum(n for _, n in updates)
    return {k: sum(st[k].float() * (n / total) for st, n in updates) for k in updates[0][0]}

# %% [markdown]
# ## Step 5. Train the centralized model (baseline)
# All 5,000 pairs in one place, 3 epochs. This is the "no privacy" upper bound.

# %%
t0 = time.time()
CURVES = {}
model = load(INIT_STATE)
CURVES["centralized"] = []
for ep in range(CFG["central_epochs"]):
    loss = train_plain(model, T_all_train, 1, seed=CFG["seed"] + ep, desc="centralized")
    v = evaluate(model, T_val)
    CURVES["centralized"].append({"step": ep + 1, "train_loss": round(loss, 4), "val_accuracy": v["accuracy"]})
    print(f"[centralized] epoch {ep + 1}: train loss {loss:.4f} | val acc {v['accuracy'] * 100:.1f}%")
CENTRAL_STATE = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
TIMINGS["centralized"] = round(time.time() - t0, 1)

# %% [markdown]
# ## Step 6. Train the federated model
# 3 rounds. In each round every client starts from the current global model, trains 1 epoch on
# its own 1,000 pairs, and sends back its weights. The server averages them (FedAvg).

# %%
def run_federated(name, sigma=None):
    global_state = {k: v.clone() for k, v in INIT_STATE.items()}
    curve, client_log = [], []
    for rnd in range(1, CFG["rounds"] + 1):
        updates = []
        for c, data in enumerate(T_train):
            model = load(global_state)
            seed = CFG["seed"] + 1000 * rnd + c
            if sigma is None:
                loss = train_plain(model, data, CFG["local_epochs"], seed, desc=f"{name} r{rnd} c{c + 1}")
                extra = {}
            else:
                loss, steps, skipped = train_dp(model, data, CFG["local_epochs"], sigma, seed, desc=f"{name} r{rnd} c{c + 1}")
                extra = {"steps": steps, "skipped_pairs": skipped}
            updates.append((trainable_state(model), len(data)))
            client_log.append({"round": rnd, "client": c + 1, "train_loss": round(loss, 4), **extra})
            print(f"  [{name}] round {rnd} client {c + 1}: local loss {loss:.4f}")
        avg = fedavg(updates)
        global_state = {**global_state, **avg}
        v = evaluate(load(global_state), T_val)
        curve.append({"step": rnd, "train_loss": round(float(np.mean([l["train_loss"] for l in client_log[-len(T_train):]])), 4),
                      "val_accuracy": v["accuracy"]})
        print(f"[{name}] round {rnd} after FedAvg: val acc {v['accuracy'] * 100:.1f}%")
    return global_state, curve, client_log


t0 = time.time()
FED_STATE, CURVES["federated"], FED_CLIENTS = run_federated("federated")
TIMINGS["federated"] = round(time.time() - t0, 1)

# %% [markdown]
# ## Step 7. Train the federated + privacy model
# Same as Step 6, but each client trains with DP-SGD. We try several noise levels.
# Higher noise = smaller epsilon = stronger privacy = usually lower accuracy.
# The noise level is chosen on the **validation** set (never the test set): the most accurate
# level whose epsilon is at most `dp_max_epsilon`.

# %%
def epsilon_for(sigma, n_client):
    acc = RDPAccountant()
    q = CFG["dp_batch"] / n_client
    steps_total = CFG["rounds"] * max(1, round(CFG["local_epochs"] * n_client / CFG["dp_batch"]))
    acc.history = [(sigma, q, steps_total)]
    return acc.get_epsilon(delta=CFG["dp_delta"])


DP_SWEEP, DP_STATES, CURVES["dp"] = [], {}, {}
t0 = time.time()
for sigma in CFG["dp_noise_levels"]:
    eps = max(epsilon_for(sigma, len(s)) for s in T_train)
    print(f"\n=== DP noise multiplier {sigma} -> epsilon {eps:.2f} (delta {CFG['dp_delta']}) ===")
    state, curve, clients = run_federated(f"fed+dp s={sigma}", sigma=sigma)
    DP_STATES[sigma] = state
    CURVES["dp"][str(sigma)] = curve
    DP_SWEEP.append({"noise_multiplier": sigma, "epsilon": round(eps, 3), "delta": CFG["dp_delta"],
                     "val_accuracy": curve[-1]["val_accuracy"],
                     "skipped_pairs": sum(c.get("skipped_pairs", 0) for c in clients)})
TIMINGS["federated_dp_sweep"] = round(time.time() - t0, 1)

ok = [d for d in DP_SWEEP if d["epsilon"] <= CFG["dp_max_epsilon"]] or DP_SWEEP
best = max(ok, key=lambda d: d["val_accuracy"])
for d in DP_SWEEP:
    d["selected"] = d is best
print("\nDP sweep (validation):")
for d in DP_SWEEP:
    print(f"  sigma {d['noise_multiplier']:<4} eps {d['epsilon']:>6.2f}  val acc {d['val_accuracy'] * 100:5.1f}%"
          + ("   <- selected" if d["selected"] else ""))
DP_STATE = DP_STATES[best["noise_multiplier"]]

# %% [markdown]
# ## Step 8. Evaluate everything on the 1,000 test pairs
# `ci95` is the 95% margin of error: with 1,000 pairs, differences under about 3 points are not meaningful.

# %%
t0 = time.time()
RESULTS["centralized"] = evaluate(load(CENTRAL_STATE), T_test)
RESULTS["federated"] = evaluate(load(FED_STATE), T_test)
for d in DP_SWEEP:
    d["test_accuracy"] = evaluate(load(DP_STATES[d["noise_multiplier"]]), T_test)["accuracy"]
RESULTS["federated_dp"] = {**evaluate(load(DP_STATE), T_test),
                           "noise_multiplier": best["noise_multiplier"], "epsilon": best["epsilon"], "delta": CFG["dp_delta"]}
TIMINGS["test_eval"] = round(time.time() - t0, 1)

print(f"\n{'model':<16}{'test accuracy':>16}{'± 95%':>9}   privacy")
for name in ["untrained", "longer_answer", "centralized", "federated", "federated_dp"]:
    r = RESULTS[name]
    priv = f"eps={r['epsilon']:.2f}" if "epsilon" in r else ("none (data pooled)" if name == "centralized" else
                                                             "data stays on clients" if name == "federated" else "-")
    print(f"{name:<16}{r['accuracy'] * 100:>15.1f}%{r['ci95'] * 100:>8.1f}   {priv}")

# %% [markdown]
# ## Step 9. Plots
# 1. Validation accuracy during training for every model.
# 2. Privacy vs accuracy: the real test accuracy at each noise level we tried.

# %%
import matplotlib
matplotlib.use("Agg") if not IN_COLAB else None
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#1d1d1b", "#8a8780", "#e6e3dc"
COL = {"centralized": "#1d1d1b", "federated": "#2f5d8a", "dp": "#b5542c"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})

fig, ax = plt.subplots(figsize=(7, 4.2))
for name in ["centralized", "federated"]:
    xs = [p["step"] for p in CURVES[name]]; ys = [p["val_accuracy"] * 100 for p in CURVES[name]]
    ax.plot(xs, ys, marker="o", lw=2, color=COL[name], label=name)
for i, (s, curve) in enumerate(CURVES["dp"].items()):
    ax.plot([p["step"] for p in curve], [p["val_accuracy"] * 100 for p in curve], marker="o", lw=1.5,
            color=COL["dp"], alpha=1.0 - 0.25 * i, ls="--", label=f"federated + DP (sigma {s})")
ax.axhline(50, color=MUTED, lw=1, ls=":")
ax.set_xlabel("pass over the training data (epoch / round)")
ax.set_ylabel("validation accuracy (%)")
ax.set_xticks(range(1, max(CFG["central_epochs"], CFG["rounds"]) + 1))
ax.grid(axis="y", color=GRID); ax.legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "training_curves.png"), dpi=200)
plt.show() if IN_COLAB else plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4.2))
sw = sorted(DP_SWEEP, key=lambda d: d["epsilon"])
ax.plot([d["epsilon"] for d in sw], [d["test_accuracy"] * 100 for d in sw], marker="o", lw=2, color=COL["dp"],
        label="federated + DP")
for d in sw:
    ax.annotate(f"sigma {d['noise_multiplier']}", (d["epsilon"], d["test_accuracy"] * 100),
                textcoords="offset points", xytext=(6, -12), fontsize=8, color=MUTED)
for name, ls in [("centralized", "-"), ("federated", "--"), ("longer_answer", ":"), ("untrained", ":")]:
    ax.axhline(RESULTS[name]["accuracy"] * 100, color=COL.get(name, MUTED), lw=1, ls=ls)
    ax.text(ax.get_xlim()[1], RESULTS[name]["accuracy"] * 100, f" {name}", va="center", fontsize=8,
            color=COL.get(name, MUTED))
ax.set_xlabel("privacy budget epsilon (lower = more private)")
ax.set_ylabel("test accuracy (%)")
ax.grid(axis="y", color=GRID)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "privacy_vs_accuracy.png"), dpi=200)
plt.show() if IN_COLAB else plt.close(fig)

# %% [markdown]
# ## Step 10. Save and download
# Models are saved as fp16 state dicts (about 130 MB each). The tokenizer and model config go in `base/`.

# %%
def save_state(state, fname):
    torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in state.items()}, os.path.join(OUT, fname))


full = lambda s: {**INIT_STATE, **s}
save_state(full(CENTRAL_STATE), "centralized.pt")
save_state(full(FED_STATE), "federated.pt")
save_state(full(DP_STATE), "federated_dp.pt")
tok.save_pretrained(os.path.join(OUT, "base"))
MODEL.config.save_pretrained(os.path.join(OUT, "base"))

report = {
    "version": "v2",
    "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu",
    "smoke_test": SMOKE,
    "config": CFG,
    "data": DATA_INFO,
    "test": RESULTS,
    "dp_sweep": DP_SWEEP,
    "curves": CURVES,
    "federated_clients": FED_CLIENTS,
    "communication": {"params_sent_per_client_per_round": n_train_params,
                      "mb_per_client_per_round_fp32": round(n_train_params * 4 / 1e6, 1)},
    "timings_sec": TIMINGS,
}
with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

zip_path = shutil.make_archive(OUT, "zip", OUT)
print("saved:", sorted(os.listdir(OUT)))
print("zip:", zip_path, f"({os.path.getsize(zip_path) / 1e6:.0f} MB)")
if IN_COLAB:
    from google.colab import files
    files.download(zip_path)
