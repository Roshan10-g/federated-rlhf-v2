"""Load UltraFeedback, clean it, split it, and shard the training pairs across clients.

Each UltraFeedback row holds a prompt, a `chosen` answer and a `rejected` answer, each scored by GPT-4.
Cleaning drops empty or identical answers, pairs whose scores differ by less than `min_margin`
(ties and near-ties are mostly noise), and duplicate prompts. Test pairs come from the official
`test_prefs` split; train and validation come from `train_prefs`, minus any prompt seen in test.
"""
import random


def last_assistant(messages):
    """The text of the last assistant turn in a chat transcript ('' if none)."""
    for m in reversed(messages or []):
        if m.get("role") == "assistant":
            return (m.get("content") or "").strip()
    return ""


def clean_row(row, min_margin):
    """One raw UltraFeedback row -> a clean pair dict, or None if it fails a filter."""
    prompt = (row.get("prompt") or "").strip()
    chosen, rejected = last_assistant(row.get("chosen")), last_assistant(row.get("rejected"))
    if not prompt or not chosen or not rejected or chosen == rejected:
        return None
    margin = float(row["score_chosen"]) - float(row["score_rejected"])
    if margin < min_margin:
        return None
    return {"id": row["prompt_id"], "prompt": prompt, "chosen": chosen, "rejected": rejected, "margin": margin}


def select_pairs(rows, n, min_margin, exclude_ids=frozenset()):
    """Take the first n clean, unique pairs from an iterable of rows, skipping excluded prompt ids."""
    out, seen = [], set(exclude_ids)
    stats = {"scanned": 0, "dropped": 0}
    for row in rows:
        stats["scanned"] += 1
        pair = clean_row(row, min_margin)
        if pair is None or pair["id"] in seen:
            stats["dropped"] += 1
            continue
        seen.add(pair["id"])
        out.append(pair)
        if len(out) >= n:
            return out, stats
    raise RuntimeError(f"only {len(out)} clean pairs found, need {n}")


def load_rows(cfg, split):
    """Shuffled rows of one dataset split (streamed when cfg['streaming'] is set)."""
    from datasets import load_dataset   # imported here so the tests don't need it
    if cfg["streaming"]:
        ds = load_dataset(cfg["dataset"], split=split, streaming=True)
        return ds.shuffle(seed=cfg["seed"], buffer_size=3000)
    return load_dataset(cfg["dataset"], split=split).shuffle(seed=cfg["seed"])


def shard_iid(pairs, n_clients, seed):
    """Split pairs at random into n_clients equal-sized, disjoint shards."""
    order = list(range(len(pairs)))
    random.Random(seed).shuffle(order)
    return [[pairs[i] for i in order[c::n_clients]] for c in range(n_clients)]


def prepare_data(cfg):
    """Returns (shards, val_pairs, test_pairs, info)."""
    test, test_stats = select_pairs(load_rows(cfg, "test_prefs"), cfg["n_test"], cfg["min_margin"])
    pool, train_stats = select_pairs(load_rows(cfg, "train_prefs"), cfg["n_train"] + cfg["n_val"],
                                     cfg["min_margin"], exclude_ids={p["id"] for p in test})
    val, train = pool[:cfg["n_val"]], pool[cfg["n_val"]:]
    shards = shard_iid(train, cfg["n_clients"], cfg["seed"])
    info = {
        "train": len(train), "val": len(val), "test": len(test),
        "client_sizes": [len(s) for s in shards],
        "test_split_scan": test_stats, "train_split_scan": train_stats,
        "mean_margin_test": round(sum(p["margin"] for p in test) / len(test), 3),
    }
    return shards, val, test, info
