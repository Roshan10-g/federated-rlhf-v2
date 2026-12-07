"""Every experiment setting lives here, so results.json records exactly what was run."""
import copy
import json
import os

DEFAULTS = dict(
    seed=42,
    dataset="HuggingFaceH4/ultrafeedback_binarized",
    base_model="distilbert-base-uncased",
    streaming=False,          # True streams rows instead of downloading the whole split
    # data
    n_train=5000, n_val=500, n_test=1000, n_clients=5,
    min_margin=1.0,           # keep pairs where the chosen answer scored >= 1 point higher
    max_len=384,              # tokens per (prompt, answer) input
    max_prompt_tokens=128,    # prompt is cut to this; the answer gets the rest
    # which weights train (same for all 3 models, so the comparison is fair)
    trainable="top2",         # "topK" = last K transformer blocks + reward head; "all" = everything
    # normal training (centralized and federated)
    batch_size=16, lr=3e-5, weight_decay=0.01, max_grad_norm=1.0,
    central_epochs=3,         # = rounds * local_epochs, so every model sees the data 3 times
    rounds=3, local_epochs=1,
    # differential privacy (DP-SGD inside each client)
    dp_noise_levels=[0.6, 1.0, 1.5],  # noise multiplier sigma; higher = more private, noisier
    dp_clip=1.0,              # each pair's gradient is clipped to this L2 norm
    dp_batch=32,              # expected batch size (Poisson sampling)
    dp_lr=1e-4,
    dp_delta=1e-4,            # < 1 / (pairs per client)
    dp_max_epsilon=8.0,       # pick the most accurate noise level with epsilon <= this
    out_dir="artifacts",
)

# A few minutes on a laptop CPU. Checks the code runs; the numbers mean nothing.
SMOKE = dict(
    n_train=40, n_val=16, n_test=24, max_len=128, max_prompt_tokens=48, batch_size=8,
    central_epochs=1, rounds=2, dp_noise_levels=[0.6, 1.5], dp_batch=4,
    streaming=True, out_dir="artifacts_smoke",
)


def make_config(smoke=False, overrides=None):
    """Defaults, then the smoke settings if asked, then explicit overrides,
    then the CFG_OVERRIDES environment variable (a JSON object)."""
    cfg = copy.deepcopy(DEFAULTS)
    if smoke:
        cfg.update(SMOKE)
    cfg.update(overrides or {})
    if os.environ.get("CFG_OVERRIDES"):
        cfg.update(json.loads(os.environ["CFG_OVERRIDES"]))
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise KeyError(f"unknown config keys: {sorted(unknown)}")
    cfg["smoke_test"] = bool(smoke)
    return cfg
