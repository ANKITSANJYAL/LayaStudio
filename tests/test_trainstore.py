"""trainstore: encoded items and state tokens on disk, and the trainers that use them.

Training reads its rows split by split from disk, tokenizes every state once into the
dataset's token cache, writes each epoch's items to a scratch file and keeps its best
weights there. None of it may change what is trained: the items, their order, the
generator's draws and the batches are the in-memory pipeline's, item for item.
"""

import json
import random
import threading

import pytest
from common import QUESTIONS, make_rows

from systemone_studio import datasets, decider, engine, trainstore

WIDE = {
    **QUESTIONS,
    "wide": {
        "type": "choice",
        "instructions": "Which of many colours is first?",
        "criteria": {f"c{i}": f"colour number {i} red green" for i in range(30)},
    },
    "described": {
        "type": "noul",
        "instructions": "Flagged?",
        "criteria": {"true": "yes red", "false": "no blue"},
    },
}


def wide_rows(n=80, seed=0):
    r = random.Random(seed)
    rows = make_rows(n, seed)
    for i, row in enumerate(rows):
        row["answers"]["wide"] = f"c{r.randrange(30)}"
        row["answers"]["described"] = r.random() < 0.5
        if i % 3 == 0:  # structured states, and long ones the window cuts
            row["state"] = {"board": row["state"].split(), "note": "mid " * r.randrange(30)}
        elif i % 3 == 1:
            row["state"] = row["state"] + " green blue" * r.randrange(40)
    text = "\n".join(json.dumps(row) for row in rows)
    return datasets.validate(WIDE, text, "t.jsonl", seed=seed)[1]


# ----------------------------------------------------------------------------- items


def test_items_read_back_exactly_as_they_were_written(tmp_path):
    items = [
        {
            "ids": [1, 2, 3, 2**31 - 1],
            "markers": [0, 2],
            "qtype": 2,
            "target": [0.1, 1 / 3, 0.0],
            "weight": 0.2,
            "key": (7, "topic"),
        },
        {
            "ids": [],
            "n": 2,
            "target": [1.0, 0.0],
            "weight": 1.0,
            "type": "score",
            "key": (1, "q", None),
        },
        {"ids": [5], "target": [1, 0], "weight": 1, "key": (2, "x", 3)},  # ints stay ints
    ]
    store = trainstore.ItemStore(tmp_path)
    for item in items:
        store.append(item)
    assert len(store) == 3 and list(store) == items
    assert store[1] == items[1] and store[-1] == items[-1] and store[0:2] == items[:2]
    assert list(store.lengths) == [4, 0, 1] and store.longest() == 4
    with pytest.raises(IndexError):
        store[3]
    store.close()
    assert not store.path.exists()


def test_batches_of_stored_items_are_the_batches_of_listed_items(tmp_path):
    rng = random.Random(4)
    items = [{"ids": [0] * rng.randrange(1, 90), "n": 2} for _ in range(700)]
    store = trainstore.ItemStore(tmp_path)
    for item in items:
        store.append(item)
    for seed in range(3):
        a, b = random.Random(seed), random.Random(seed)
        assert engine.make_batches(items, 8, a) == engine.make_batches(store, 8, b)
        assert a.getstate() == b.getstate()
        a, b = random.Random(seed), random.Random(seed)
        assert decider.token_batches(items, 8, 300, a) == decider.token_batches(store, 8, 300, b)
        assert a.getstate() == b.getstate()


# ----------------------------------------------------------------------------- the token cache


def test_a_cache_is_made_once_and_read_again(tmp_path):
    rows = [{"state": f"row {i} " * (i % 7)} for i in range(50)]
    calls = []

    def tokenize(row):
        calls.append(1)
        return [len(w) for w in row["state"].split()] + [i for i in range(len(row["state"]) % 9)]

    identity = {"kind": "test", "tokenizer": "t1"}
    cache = trainstore.ensure_cache(tmp_path, rows, identity, tokenize, cap=5)
    assert cache.created and len(calls) == 50
    assert [cache[i] for i in range(50)] == [tokenize(r)[:5] for r in rows]
    assert [cache.full_length(i) for i in range(50)] == [len(tokenize(r)) for r in rows]
    cache.close()
    calls.clear()
    again = trainstore.ensure_cache(tmp_path, rows, identity, tokenize, cap=5)
    assert not again.created and not calls and again[7] == tokenize(rows[7])[:5]
    again.close()
    # Another tokenizer, or another cap: another cache, never the old one's ids.
    other = trainstore.ensure_cache(tmp_path, rows, {**identity, "tokenizer": "t2"}, tokenize, 5)
    longer = trainstore.ensure_cache(tmp_path, rows, identity, tokenize, cap=None)
    assert other.created and longer.created and longer[3] == tokenize(rows[3])
    other.close()
    longer.close()
    assert len(list((tmp_path / "cache").glob("tokens-*"))) == 3
    assert not list((tmp_path / "cache").glob(".tokens-*"))


@pytest.mark.parametrize("damage", ["incomplete", "truncated", "garbage"])
def test_a_cache_that_is_not_whole_is_made_again(tmp_path, damage):
    rows = [{"state": "a b c"}] * 10
    identity = {"kind": "test"}
    trainstore.ensure_cache(tmp_path, rows, identity, lambda r: [1, 2, 3]).close()
    (folder,) = (tmp_path / "cache").iterdir()
    if damage == "incomplete":
        meta = json.loads((folder / "meta.json").read_text())
        (folder / "meta.json").write_text(json.dumps({**meta, "complete": False}))
    elif damage == "truncated":
        (folder / "ids.bin").write_bytes((folder / "ids.bin").read_bytes()[:-4])
    else:
        (folder / "meta.json").write_text("{not json")
    cache = trainstore.ensure_cache(tmp_path, rows, identity, lambda r: [1, 2, 3])
    assert cache.created and cache[9] == [1, 2, 3]
    cache.close()


def test_runs_making_the_same_cache_at_once_share_one(tmp_path):
    rows = [{"state": str(i)} for i in range(3000)]
    caches, errors = [], []

    def make():
        try:
            caches.append(
                trainstore.ensure_cache(tmp_path, rows, {"k": 1}, lambda r: [int(r["state"])])
            )
        except Exception as error:  # noqa: BLE001
            errors.append(error)

    threads = [threading.Thread(target=make) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors and len(caches) == 4
    assert all(c[2999] == [2999] for c in caches)
    for cache in caches:
        cache.close()
    assert len(list((tmp_path / "cache").glob("tokens-*"))) == 1
    assert not list((tmp_path / "cache").glob(".tokens-*"))


def test_the_memo_answers_as_the_tokenizer_does_and_shares_nothing():
    class Tok:
        mask_token = "<m>"
        calls = 0

        def __call__(self, text, add_special_tokens=False):
            Tok.calls += 1
            return {"input_ids": [ord(c) for c in text]}

        def encode(self, text):
            Tok.calls += 1
            return [ord(c) for c in text]

    memo = trainstore.MemoTokens(Tok(), size=2, longest=10)
    first = memo("abc")
    first["input_ids"].append(0)  # a caller changing its answer changes no later answer
    assert memo("abc") == {"input_ids": [97, 98, 99]} and Tok.calls == 1
    assert memo.encode("abc") == [97, 98, 99] and memo.mask_token == "<m>"
    memo("x" * 50)
    memo("x" * 50)  # long texts are not kept
    assert Tok.calls == 4


# ----------------------------------------------------------------------------- the encoders


def laya_tokenizer(folder):
    """A word-level tokenizer in Laya's layout (tokenizer.json, tokenizer_config.json)."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    from systemone_studio.laya_mlx_free import laya_mlx_module

    words = ["[PAD]", "[CLS]", "[SEP]", "[MASK]", "[UNK]", ":", "?", "{", "}", "[", "]", '"', ","]
    words += ["alpha", "beta", "gamma", "low", "mid", "high", "red", "green", "blue", "board"]
    words += ["choice", "score", "noul", "question", "level", "false", "true", "note", "colour"]
    vocab = {w: i for i, w in enumerate(dict.fromkeys(words))}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    folder.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(folder / "tokenizer.json"))
    config = {
        "cls_token": "[CLS]",
        "sep_token": "[SEP]",
        "pad_token": "[PAD]",
        "mask_token": "[MASK]",
    }
    (folder / "tokenizer_config.json").write_text(json.dumps(config))
    return laya_mlx_module("tokenizer").Tokenizer(folder)


def same_pipelines(tmp_path, encode, tok, cfg, rows, questions, make_state, cap, **extra):
    """encode() of rows in memory and from the caches, twice each way (an epoch shuffling
    options, then a probe that does not): the same items, skips and generator state."""
    weights = engine.class_weights(rows, questions)
    cache = trainstore.ensure_cache(tmp_path, rows, {"t": 1}, make_state, cap=cap)
    for shuffle, rng_seed in ((True, 11), (False, None)):
        a = random.Random(rng_seed) if rng_seed is not None else None
        b = random.Random(rng_seed) if rng_seed is not None else None
        plain, skipped = encode(tok, cfg, rows, questions, a, shuffle, weights, **extra)
        store = trainstore.ItemStore(tmp_path)
        lazy, lazy_skipped = encode(
            tok, cfg, rows, questions, b, shuffle, weights, states=cache, out=store, **extra
        )
        assert lazy is store and list(lazy) == plain and lazy_skipped == skipped
        assert len(plain) > 0
        if a is not None:
            assert a.getstate() == b.getstate()
        store.close()
    cache.close()
    return plain, skipped


def test_laya_items_from_cached_states_are_the_items(tmp_path):
    tok = laya_tokenizer(tmp_path / "tokenizer")
    rows = wide_rows()
    for max_len, head in ((512, 192), (40, 24), (24, 20)):  # cut states, clipped and lost options
        cfg = {"max_len": max_len, "head_max_len": head}
        _, skipped = same_pipelines(
            tmp_path / f"{max_len}",
            engine.encode_items,
            tok,
            cfg,
            rows,
            WIDE,
            lambda row: engine.laya_state_ids(tok, row["state"]),
            max_len,
        )
        if max_len == 24:
            assert skipped > 0  # the wide question's options no longer all fit


def test_the_cached_sequence_is_laya_mlxs_sequence(tmp_path):
    tok = laya_tokenizer(tmp_path / "tokenizer")
    r = random.Random(1)
    for qid, qdef in WIDE.items():
        q = engine.internal_question(qdef)
        k = len(engine.render_options(q))
        for _ in range(20):
            state = " ".join(
                r.choice(["red", "blue", "alpha", "zzz", "[MASK]"]) for _ in range(r.randrange(80))
            )
            order = list(range(k))
            r.shuffle(order)
            max_len, head = r.choice([(512, 192), (60, 40), (30, 20)])
            expected = engine.build_sequence(tok, state, q, max_len, head, order)
            ids = engine.laya_state_ids(tok, state)[:max_len]
            assert engine.sequence_from_state(tok, ids, q, max_len, head, order) == expected


torch = None


def needs_torch():
    global torch
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")


def test_julia_items_from_cached_states_are_the_items(tmp_path):
    needs_torch()
    import tiny

    from systemone_studio import julia

    checkpoint = tiny.julia_checkpoint(tmp_path / "julia")
    tok = julia.tokenizer(checkpoint)
    rows = wide_rows()
    for max_len, head in ((8192, 512), (60, 40)):
        cfg = {"max_len": max_len, "head_max_len": head}
        same_pipelines(
            tmp_path / f"{max_len}",
            julia.encode_items,
            tok,
            cfg,
            rows,
            WIDE,
            lambda row: julia.state_tokens(tok, row["state"]),
            max_len,
        )


def test_decider_items_from_cached_contexts_are_the_items(tmp_path):
    needs_torch()
    import tiny

    checkpoint = tiny.decider_checkpoint(tmp_path / "decider")
    prompter = decider.Prompter(decider.Tokens(checkpoint), decider.config(checkpoint))
    memo = decider.Prompter(
        trainstore.MemoTokens(decider.Tokens(checkpoint)), decider.config(checkpoint)
    )
    rows = wide_rows()
    for cap in (None, 7):
        hp = {**decider.HYPERPARAMETERS, "max_state_tokens": cap, "max_train_options": 5}
        cache = decider.context_cache(
            prompter, checkpoint, rows, {"sha256": "x"}, tmp_path / str(cap), hp
        )
        for shuffle in (True, False):
            a, b = random.Random(3), random.Random(3)
            plain, skipped = decider.encode_items(prompter, rows, WIDE, a, shuffle, None, hp)
            store = trainstore.ItemStore(tmp_path)
            lazy, lazy_skipped = decider.encode_items(
                memo, rows, WIDE, b, shuffle, None, hp, contexts=cache, out=store
            )
            assert list(lazy) == plain and lazy_skipped == skipped and a.getstate() == b.getstate()
            store.close()
        cache.close()


# ----------------------------------------------------------------------------- training


def test_best_weights_wait_on_disk_and_come_back_exactly(tmp_path):
    needs_torch()
    from systemone_studio import torch_engine

    model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Linear(3, 2))
    model[0].weight.requires_grad_(False)
    torch_engine.save_trainable(model, tmp_path / "best.pt")
    saved = {n: p.detach().clone() for n, p in model.named_parameters()}
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    torch_engine.restore_trainable(model, tmp_path / "best.pt")
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert torch.equal(p, saved[name])
        else:  # frozen weights were never saved, so never restored
            assert torch.equal(p, saved[name] + 1.0)


def test_training_leaves_its_cache_and_not_its_scratch(tmp_path, monkeypatch):
    """A Julia fine-tune on PyTorch: the scratch folder is gone after it, the dataset keeps one
    token cache, and a second run reads it instead of making another."""
    needs_torch()
    import tiny

    from systemone_studio import torch_engine

    monkeypatch.setenv("LAYASTUDIO_DEVICE", "cpu")
    checkpoint = tiny.julia_checkpoint(tmp_path / "julia")
    workspace = tmp_path / "ws"
    text = "\n".join(json.dumps(r) for r in make_rows(60))
    meta = engine.create_dataset("tiny", QUESTIONS, text, "t.jsonl", workspace=workspace)
    hp = {**engine.hyperparameters("julia"), "epochs": 2, "batch_size": 8}
    made = []
    real = trainstore.ensure_cache

    def recording(*args, **kwargs):
        cache = real(*args, **kwargs)
        made.append(cache.created)
        return cache

    monkeypatch.setattr(trainstore, "ensure_cache", recording)
    for run_id in ("a", "b"):
        spec = {"run_id": run_id, "dataset": meta["id"], "base_model": f"path:{checkpoint}"}
        summary = torch_engine.fit(spec, hp, lambda kind, **d: None, workspace)
        assert summary["train_decisions"] > 0
        assert not (workspace / "runs" / run_id / ".scratch").exists()
        assert (workspace / "runs" / run_id / "model" / "model.safetensors").is_file()
    assert made == [True, False]
    caches = list((workspace / "datasets" / meta["id"] / "cache").glob("tokens-*"))
    assert len(caches) == 1
