import pytest

from fedrlhf.data import clean_row, last_assistant, select_pairs, shard_iid


def row(pid, prompt="Q?", chosen="good", rejected="bad", sc=8.0, sr=4.0):
    return {"prompt_id": pid, "prompt": prompt, "score_chosen": sc, "score_rejected": sr,
            "chosen": [{"role": "user", "content": prompt}, {"role": "assistant", "content": chosen}],
            "rejected": [{"role": "user", "content": prompt}, {"role": "assistant", "content": rejected}]}


def test_last_assistant_takes_final_assistant_turn():
    msgs = [{"role": "assistant", "content": "first"}, {"role": "user", "content": "x"},
            {"role": "assistant", "content": "  last  "}]
    assert last_assistant(msgs) == "last"
    assert last_assistant([]) == ""


@pytest.mark.parametrize("bad", [
    row("a", prompt="  "),                 # empty prompt
    row("a", chosen=""),                   # empty answer
    row("a", chosen="same", rejected="same"),
    row("a", sc=5.0, sr=4.5),              # margin 0.5 < 1
    row("a", sc=4.0, sr=4.0),              # tie
])
def test_clean_row_drops_bad_pairs(bad):
    assert clean_row(bad, min_margin=1.0) is None


def test_clean_row_keeps_good_pair():
    p = clean_row(row("a"), min_margin=1.0)
    assert p == {"id": "a", "prompt": "Q?", "chosen": "good", "rejected": "bad", "margin": 4.0}


def test_select_pairs_dedupes_and_excludes_test_prompts():
    rows = [row("t1"), row("a"), row("a"), row("b"), row("c")]
    pairs, stats = select_pairs(rows, n=2, min_margin=1.0, exclude_ids={"t1"})
    assert [p["id"] for p in pairs] == ["a", "b"]      # t1 excluded, duplicate a skipped
    assert stats == {"scanned": 4, "dropped": 2}


def test_select_pairs_fails_loudly_when_short():
    with pytest.raises(RuntimeError):
        select_pairs([row("a")], n=5, min_margin=1.0)


def test_shard_iid_is_disjoint_complete_and_balanced():
    pairs = [{"id": i} for i in range(100)]
    shards = shard_iid(pairs, n_clients=5, seed=0)
    ids = [p["id"] for s in shards for p in s]
    assert sorted(ids) == list(range(100))             # nothing lost, nothing duplicated
    assert {len(s) for s in shards} == {20}
    assert shard_iid(pairs, 5, seed=0) == shards       # reproducible
