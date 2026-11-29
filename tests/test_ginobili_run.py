"""Production driver smoke + resume tests on the tiny grafted model."""
import json

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from ginobili import EXPERTS, GinobiliConfig, graft_model
from ginobili.run import TrainConfig, run_training

GCFG = GinobiliConfig(expert_intermediate=32)

RECORDS = [
    {"id": f"r-{i}", "teacher": "Muse", "experts": [EXPERTS[i % 12]],
     "domain": "test", "language": "en", "type": "chat", "difficulty": 1,
     "grade": None,
     "messages": [{"role": "user", "content": f"Question number {i}?"},
                  {"role": "assistant", "content": f"Answer number {i}."}]}
    for i in range(6)
]


def byte_tokenize(text: str):
    return list(text.encode("utf-8"))


def tiny_grafted():
    torch.manual_seed(3)
    cfg = LlamaConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, vocab_size=256)
    model = LlamaForCausalLM(cfg)
    graft_model(model, GCFG)
    return model


def write_corpus(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in RECORDS[:3]))
    (corpus / "b.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in RECORDS[3:]))
    return corpus


def read_log(path):
    return [json.loads(line) for line in open(path) if line.strip()]


class HFStyleTokenizer:
    """Mimics an HF tokenizer: ``encode`` prepends BOS unless told not to.

    Byte ids are shifted into [3, 252] so they can never collide with
    pad (0), BOS (1) or EOS (2). Run 1's driver wrapped plain
    ``tokenizer.encode``, so this stub reproduces the exact production
    condition -- a BOS stamped at every segment -- that the contract
    tests below guard against.
    """

    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0

    def encode(self, text, add_special_tokens=True):
        ids = [3 + (b % 250) for b in text.encode("utf-8")]
        return [self.bos_token_id] + ids if add_special_tokens else ids


def capture_batches(model):
    """Spy on model.forward; returns (captured, restore) for the batches
    the model actually receives during run_training."""
    captured = []
    original = model.forward

    def spy(input_ids=None, labels=None, **kwargs):
        captured.append((input_ids.clone(),
                         None if labels is None else labels.clone()))
        return original(input_ids=input_ids, labels=labels, **kwargs)

    model.forward = spy
    return captured, lambda: setattr(model, "forward", original)


def make_cfg(tmp_path, corpus, epochs, log_name):
    # 6 records, batch_size 2 -> 3 steps per epoch. eos_id=None: the
    # byte tokenizer has no EOS of its own, so the driver falls back to
    # the tokenizer's ids (none) instead of TrainConfig's production
    # default of 128009, which is out of the tiny model's vocab.
    return TrainConfig(
        corpus_dirs=[str(corpus)], epochs=epochs, batch_size=2, lr=1e-3,
        warmup_steps=1, min_lr_ratio=0.1, max_len=512, k_choices=(2, 6, 12),
        seed=11, checkpoint_dir=str(tmp_path / "ckpts"),
        checkpoint_every_steps=2, log_path=str(tmp_path / log_name),
        supervision_weight=1.0, eos_id=None)


def test_driver_smoke(tmp_path):
    corpus = write_corpus(tmp_path)
    model = tiny_grafted()
    cfg = make_cfg(tmp_path, corpus, epochs=1, log_name="log.jsonl")
    summary = run_training(model, byte_tokenize, cfg, ginobili_config=GCFG)

    assert summary["steps"] == 3
    lines = read_log(cfg.log_path)
    assert [line["step"] for line in lines] == [1, 2, 3]
    assert all(line["loss"] == line["loss"] for line in lines)  # finite
    assert all(line["k"] in (2, 6, 12) for line in lines)
    assert lines[0]["routing_supervision"] is not None

    ckpt_root = tmp_path / "ckpts"
    assert (ckpt_root / "LATEST").read_text().strip() == "step-3"
    final = ckpt_root / "step-3"
    manifest = json.loads((final / "run_manifest.json").read_text())
    assert manifest["step"] == 3 and manifest["epoch"] == 0
    assert set(manifest["shards"]) == set(EXPERTS)
    for name in EXPERTS:
        assert (final / "shards" / f"{name}.pt").exists()


def test_resume_continues_without_repeating_steps(tmp_path):
    corpus = write_corpus(tmp_path)
    ckpt_root = tmp_path / "ckpts"

    model = tiny_grafted()
    cfg1 = make_cfg(tmp_path, corpus, epochs=1, log_name="log1.jsonl")
    summary1 = run_training(model, byte_tokenize, cfg1, ginobili_config=GCFG)
    assert summary1["steps"] == 3  # checkpoints at step-2 and step-3

    model2 = tiny_grafted()
    cfg2 = make_cfg(tmp_path, corpus, epochs=2, log_name="log2.jsonl")
    summary2 = run_training(model2, byte_tokenize, cfg2, ginobili_config=GCFG,
                            resume_from=str(ckpt_root / "step-3"))
    assert summary2["steps"] == 6

    log1 = read_log(cfg1.log_path)
    log2 = read_log(cfg2.log_path)
    assert log2[0]["step"] == 4  # resumed log starts right after the checkpoint
    combined = [line["step"] for line in log1 + log2]
    assert combined == [1, 2, 3, 4, 5, 6]  # no step numbers repeat

    final_manifest = json.loads(
        (ckpt_root / "step-6" / "run_manifest.json").read_text())
    assert final_manifest["step"] == 6
    assert (ckpt_root / "LATEST").read_text().strip() == "step-6"

    # The resumed model actually carries the first run's training: its
    # expert weights differ from a fresh graft's zero-init down projections.
    from ginobili import expert_weight_movement
    movement = expert_weight_movement(model2)
    assert sum(movement.values()) > 0


# ------------------------------------------- tokenization contract (driver)

def _contract_cfg(tmp_path, corpus, batch_size, max_len):
    # eos_id=None: fall back to the stub tokenizer's own ids (BOS 1,
    # EOS 2), the behavior these contract tests assert against.
    return TrainConfig(
        corpus_dirs=[str(corpus)], epochs=1, batch_size=batch_size,
        lr=1e-3, warmup_steps=0, max_len=max_len, k_choices=(6,), seed=5,
        checkpoint_dir=str(tmp_path / "ckpts"), checkpoint_every_steps=100,
        log_path=str(tmp_path / "log.jsonl"), supervision_weight=1.0,
        eos_id=None)


def _unpadded_rows(input_ids, labels, pad_id):
    for row_ids, row_labels in zip(input_ids.tolist(), labels.tolist()):
        pairs = [(t, l) for t, l in zip(row_ids, row_labels) if t != pad_id]
        yield [t for t, _ in pairs], [l for _, l in pairs]


def test_driver_tokenization_contract(tmp_path):
    # Audit P2: run the production driver with an HF-style tokenizer
    # and assert on the batches the model actually receives -- exactly
    # one BOS per record, and a supervised EOS closing the assistant
    # span. Fails on any driver that lets the tokenizer stamp specials
    # per segment or drops EOS (both run-1 defects).
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in RECORDS[:2]))
    tok = HFStyleTokenizer()
    model = tiny_grafted()
    captured, restore = capture_batches(model)
    try:
        run_training(model, tok,
                     _contract_cfg(tmp_path, corpus, batch_size=2,
                                   max_len=512),
                     ginobili_config=GCFG)
    finally:
        restore()
    assert captured, "driver never fed the model a batch"
    rows = [row for input_ids, labels in captured
            for row in _unpadded_rows(input_ids, labels, tok.pad_token_id)]
    assert len(rows) == 2
    for ids, labs in rows:
        assert ids[0] == tok.bos_token_id
        assert ids.count(tok.bos_token_id) == 1  # not one per segment
        assert ids[-1] == tok.eos_token_id
        assert labs[-1] == tok.eos_token_id  # EOS is supervised
        assert ids.count(tok.eos_token_id) == 1  # one assistant span
        assert labs[0] == -100  # BOS masked from the loss
        assert any(l != -100 for l in labs)


def test_driver_splits_overlong_record_without_dropping_segments(tmp_path):
    # An over-long record is split at segment boundaries into multiple
    # training examples instead of dropping its tail: the first example
    # ends at a segment boundary with its supervised EOS, the single
    # over-long user segment is hard-cut into its own example, and the
    # final assistant segment is still trained on, EOS intact. (The
    # pre-split driver behavior trained on the first example only and
    # silently dropped the rest of the record.)
    from ginobili.data import render_record, tokenize_fn_for

    record = {"id": "long-1", "teacher": "Muse", "experts": ["Syntax"],
              "domain": "test", "language": "en", "type": "chat",
              "difficulty": 1, "grade": None,
              "messages": [
                  {"role": "user", "content": "u" * 10},
                  {"role": "assistant", "content": "a" * 10},
                  {"role": "user", "content": "u" * 200},
                  {"role": "assistant", "content": "b" * 10}]}
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.jsonl").write_text(json.dumps(record) + "\n")

    tok = HFStyleTokenizer()
    tokfn = tokenize_fn_for(tok)
    seg_lens = [len(tokfn(text)) + (1 if is_asst else 0)
                for text, is_asst in render_record(record)]
    max_len = 60
    # The setup really is over-long, and only the first two segments fit
    # in the first example; segment 3 alone exceeds the limit.
    assert 1 + sum(seg_lens) > max_len
    assert 1 + seg_lens[0] + seg_lens[1] <= max_len
    assert 1 + seg_lens[0] + seg_lens[1] + seg_lens[2] > max_len
    assert seg_lens[2] > max_len - 1
    expected_len = 1 + seg_lens[0] + seg_lens[1]  # BOS + user + assistant+EOS

    model = tiny_grafted()
    captured, restore = capture_batches(model)
    try:
        run_training(model, tok,
                     _contract_cfg(tmp_path, corpus, batch_size=1,
                                   max_len=max_len),
                     ginobili_config=GCFG)
    finally:
        restore()
    rows = [row for input_ids, labels in captured
            for row in _unpadded_rows(input_ids, labels, tok.pad_token_id)]
    assert len(rows) == 3
    # The loader shuffles, so match rows by their (distinct) lengths.
    by_len = {len(ids): (ids, labs) for ids, labs in rows}
    assert set(by_len) == {expected_len, max_len, 1 + seg_lens[3]}
    ids, labs = by_len[expected_len]
    assert ids[-1] == tok.eos_token_id
    assert labs[-1] == tok.eos_token_id
    assert ids.count(tok.bos_token_id) == 1
    assert ids.count(tok.eos_token_id) == 1
    # The over-long user segment is hard-cut into its own example:
    # exactly max_len long, one BOS, no EOS, nothing supervised.
    ids, labs = by_len[max_len]
    assert ids.count(tok.bos_token_id) == 1
    assert ids.count(tok.eos_token_id) == 0
    assert all(l == -100 for l in labs)
    # The final assistant segment survives as its own example with its
    # supervised EOS -- the span the old behavior dropped entirely.
    ids, labs = by_len[1 + seg_lens[3]]
    assert ids[-1] == tok.eos_token_id
    assert labs[-1] == tok.eos_token_id
    assert ids.count(tok.bos_token_id) == 1
    assert ids.count(tok.eos_token_id) == 1


# ------------------------------------------- special-token id resolution

def test_special_ids_resolution():
    # The EOS the model is taught is a deliberate config choice, not
    # whatever the tokenizer reports. TrainConfig defaults eos_id to
    # 128009 (<|eot_id|>, the id llama.cpp stops on for
    # Llama-3.1-Instruct), overriding a tokenizer's eos_token_id --
    # for the real Llama tokenizer that is 128001 (<|end_of_text|>),
    # which generation never stops on. The pre-fix driver read
    # tokenizer.eos_token_id directly, teaching the wrong stop id.
    from ginobili.run import _resolve_special_ids
    tok = HFStyleTokenizer()  # bos_token_id 1, eos_token_id 2
    cfg = TrainConfig(corpus_dirs=[])
    assert cfg.eos_id == 128009
    assert _resolve_special_ids(tok, cfg) == (1, 128009)
    # None falls back to the tokenizer's own ids.
    cfg = TrainConfig(corpus_dirs=[], bos_id=None, eos_id=None)
    assert _resolve_special_ids(tok, cfg) == (1, 2)
    # Explicit ids win outright.
    cfg = TrainConfig(corpus_dirs=[], bos_id=7, eos_id=8)
    assert _resolve_special_ids(tok, cfg) == (7, 8)
    # A plain callable tokenizer carries no special ids at all.
    cfg = TrainConfig(corpus_dirs=[], bos_id=None, eos_id=None)
    assert _resolve_special_ids(byte_tokenize, cfg) == (None, None)


def test_driver_default_eos_is_eot(tmp_path):
    # End to end through the production driver with NO eos override:
    # the batches the model receives close the assistant span with the
    # supervised 128009, not the stub tokenizer's eos_token_id (2).
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in RECORDS[:2]))
    tok = HFStyleTokenizer()
    torch.manual_seed(3)
    cfg_model = LlamaConfig(hidden_size=64, intermediate_size=128,
                            num_hidden_layers=2, num_attention_heads=4,
                            num_key_value_heads=2, vocab_size=128256)
    model = LlamaForCausalLM(cfg_model)
    graft_model(model, GCFG)
    cfg = TrainConfig(
        corpus_dirs=[str(corpus)], epochs=1, batch_size=2, lr=1e-3,
        warmup_steps=0, max_len=512, k_choices=(6,), seed=5,
        checkpoint_dir=str(tmp_path / "ckpts"), checkpoint_every_steps=100,
        log_path=str(tmp_path / "log.jsonl"), supervision_weight=1.0)
    captured, restore = capture_batches(model)
    try:
        summary = run_training(model, tok, cfg, ginobili_config=GCFG)
    finally:
        restore()
    assert summary["eos_id"] == 128009
    assert summary["bos_id"] == tok.bos_token_id
    rows = [row for input_ids, labels in captured
            for row in _unpadded_rows(input_ids, labels, tok.pad_token_id)]
    assert len(rows) == 2
    for ids, labs in rows:
        assert ids[0] == tok.bos_token_id
        assert ids.count(tok.bos_token_id) == 1
        assert ids[-1] == 128009
        assert labs[-1] == 128009  # the taught stop id is supervised
        assert ids.count(128009) == 1  # one assistant span
        assert tok.eos_token_id not in ids  # tokenizer's EOS never used
