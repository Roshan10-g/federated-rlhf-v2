import torch

from conftest import CLS, PAD, SEP
from fedrlhf.encoding import encode_many, pad, tokenize_pairs


def test_layout_is_cls_prompt_sep_answer_sep(tok):
    [ids] = encode_many(tok, ["a bb"], ["ccc"], max_len=16, max_prompt_tokens=5)
    assert ids == [CLS, 11, 12, SEP, 13, SEP]


def test_prompt_is_cut_and_answer_fills_the_rest(tok):
    prompt, answer = " ".join(["p"] * 50), " ".join(["a"] * 50)
    [ids] = encode_many(tok, [prompt], [answer], max_len=16, max_prompt_tokens=5)
    assert len(ids) == 16
    assert ids[1:6] == [11] * 5 and ids[6] == SEP      # 5 prompt tokens then [SEP]
    assert ids[-1] == SEP


def test_tokenize_pairs_shares_the_prompt(tok, cfg):
    [p] = tokenize_pairs(tok, [{"prompt": "q", "chosen": "yes", "rejected": "no"}], cfg)
    assert p["c"][:3] == p["r"][:3] == [CLS, 11, SEP]


def test_pad_builds_ids_and_mask():
    ids, mask = pad([[1, 2, 3], [1, 2]], pad_id=PAD, device="cpu")
    assert ids.tolist() == [[1, 2, 3], [1, 2, PAD]]
    assert mask.tolist() == [[1, 1, 1], [1, 1, 0]]
    assert ids.dtype == torch.long
