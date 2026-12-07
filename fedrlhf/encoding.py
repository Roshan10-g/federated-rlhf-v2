"""Turn (prompt, answer) text into DistilBERT input ids.

Each input is `[CLS] prompt [SEP] answer [SEP]`. The prompt is cut to `max_prompt_tokens`
and the answer fills the rest of `max_len`. Training and the demo app both use this module,
so a reward model always sees inputs encoded exactly the way it was trained on.
"""
import torch


def encode_many(tok, prompts, answers, max_len, max_prompt_tokens):
    P = tok(list(prompts), add_special_tokens=False)["input_ids"]
    A = tok(list(answers), add_special_tokens=False)["input_ids"]
    out = []
    for p, a in zip(P, A):
        p = p[:max_prompt_tokens]
        a = a[:max_len - len(p) - 3]
        out.append([tok.cls_token_id] + p + [tok.sep_token_id] + a + [tok.sep_token_id])
    return out


def tokenize_pairs(tok, pairs, cfg):
    """Pair dicts -> [{'c': chosen ids, 'r': rejected ids}, ...]."""
    prompts = [p["prompt"] for p in pairs]
    kw = dict(max_len=cfg["max_len"], max_prompt_tokens=cfg["max_prompt_tokens"])
    chosen = encode_many(tok, prompts, [p["chosen"] for p in pairs], **kw)
    rejected = encode_many(tok, prompts, [p["rejected"] for p in pairs], **kw)
    return [{"c": c, "r": r} for c, r in zip(chosen, rejected)]


def pad(seqs, pad_id, device):
    """Right-pad a list of id lists into (input_ids, attention_mask) tensors."""
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, :len(s)] = 1
    return ids.to(device), mask.to(device)
