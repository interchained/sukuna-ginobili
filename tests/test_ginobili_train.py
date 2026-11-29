"""Gate 1 (expert awakening) in miniature: train the tiny grafted model on
real standard-shape records and verify learning actually happens."""
import torch
from torch.utils.data import DataLoader
from transformers import LlamaConfig, LlamaForCausalLM

from ginobili import (GinobiliConfig, GinobiliDataset, collate,
                      expert_weight_movement, graft_model, train_steps)

RECORDS = [
    {"id": "t-1", "teacher": "Muse", "experts": ["Abacus"], "domain": "mathematics",
     "language": "en", "type": "chat", "difficulty": 2, "grade": None,
     "messages": [{"role": "user", "content": "What is 17 + 25?"},
                  {"role": "assistant", "content": "17 + 25 = 42."}]},
    {"id": "t-2", "teacher": "Muse", "experts": ["Hearth"], "domain": "conversation",
     "language": "en", "type": "chat", "difficulty": 1, "grade": None,
     "messages": [{"role": "user", "content": "Hello, how are you?"},
                  {"role": "assistant", "content": "Hello! I am well, thank you for asking."}]},
    {"id": "t-3", "teacher": "Muse", "experts": ["Operator", "Abacus"],
     "domain": "agentic", "language": "en", "type": "tool_trajectory",
     "difficulty": 3, "grade": None,
     "messages": [{"role": "user", "content": "What is 6 * 7?"},
                  {"role": "assistant", "tool_call": {"name": "calculator",
                                                      "arguments": {"expression": "6*7"}}},
                  {"role": "tool", "name": "calculator", "content": "42"},
                  {"role": "assistant", "content": "6 * 7 = 42."}]},
]


def byte_tokenize(text: str):
    return list(text.encode("utf-8"))


def tiny_grafted():
    torch.manual_seed(1)
    cfg = LlamaConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, vocab_size=256)
    model = LlamaForCausalLM(cfg)
    graft_model(model, GinobiliConfig(expert_intermediate=32))
    return model


def test_assistant_span_masking():
    ds = GinobiliDataset(RECORDS, byte_tokenize)
    ex = ds[0]
    labeled = [t for t in ex["labels"] if t != -100]
    text = bytes(labeled).decode("utf-8")
    assert "42" in text and "17 + 25" in text  # assistant span carries loss
    user_only = bytes(t for t in ex["input_ids"]).decode("utf-8")
    assert "What is" in user_only  # user text present in inputs
    tool_ex = ds[2]
    tool_labels = bytes(t for t in tool_ex["labels"] if t != -100).decode("utf-8")
    assert "tool_call" in tool_labels  # tool calls are learned
    assert tool_ex["expert_target"][9] == 1.0  # Operator tagged


def test_gate1_awakening_in_miniature():
    model = tiny_grafted()
    ds = GinobiliDataset(RECORDS, byte_tokenize)
    loader = DataLoader(ds, batch_size=3, collate_fn=collate)
    batches = list(loader) * 4  # 4 steps over the same 3 records
    before = expert_weight_movement(model)
    assert all(v == 0.0 for v in before.values())
    logs = train_steps(model, batches, lr=5e-3, k_choices=(12,), seed=0)
    after = expert_weight_movement(model)
    # Full-court steps route every token to every expert: the whole bench wakes.
    assert all(v > 0.0 for v in after.values()), after
    assert logs[-1]["loss"] < logs[0]["loss"] + 1.0  # no divergence
    assert logs[0]["routing_supervision"] is not None


def test_k_sampling_runs():
    model = tiny_grafted()
    ds = GinobiliDataset(RECORDS, byte_tokenize)
    loader = DataLoader(ds, batch_size=3, collate_fn=collate)
    logs = train_steps(model, list(loader) * 3, lr=1e-3,
                       k_choices=(2, 6, 12), seed=3)
    assert {log["k"] for log in logs} <= {2, 6, 12}
    assert all(log["loss"] == log["loss"] for log in logs)  # finite


def test_bos_once_and_eos_supervised():
    # Run-1 regression: training sequences carried a BOS per segment and
    # no EOS anywhere, so the model never learned to stop. The dataset
    # now owns special tokens: one BOS per record, supervised EOS after
    # every assistant segment. Ids 256/257 sit outside the byte range.
    ds = GinobiliDataset(RECORDS, byte_tokenize, bos_id=256, eos_id=257)
    ex0 = ds[0]
    assert ex0["input_ids"][0] == 256
    assert ex0["input_ids"].count(256) == 1
    assert ex0["labels"][0] == -100  # BOS is not supervised
    assert ex0["input_ids"].count(257) == 1  # one assistant message
    assert all(lab == 257 for t, lab in zip(ex0["input_ids"], ex0["labels"])
               if t == 257)  # EOS carries loss
    ex2 = ds[2]
    assert ex2["input_ids"].count(257) == 2  # tool_call + final answer
    plain = GinobiliDataset(RECORDS, byte_tokenize)
    assert 257 not in plain[0]["input_ids"]  # defaults unchanged


def test_routing_supervision_seq_len_invariant():
    # Regression guard: the routing KL must be a per-token mean. Under
    # the old batchmean reduction it grew linearly with sequence length
    # and swamped the LM loss in the combined objective.
    from ginobili.experts import routing_supervision_loss
    torch.manual_seed(0)
    probs = torch.softmax(torch.randn(2, 4, 12), dim=-1)
    base_targets = torch.zeros(2, 12)
    base_targets[:, 3] = 1.0
    short = routing_supervision_loss(
        probs, base_targets.unsqueeze(1).expand_as(probs), 0.5)
    long_probs = probs.repeat(1, 4, 1)
    long = routing_supervision_loss(
        long_probs, base_targets.unsqueeze(1).expand_as(long_probs), 0.5)
    assert torch.allclose(short, long, atol=1e-6), (short, long)


class _FakeHFTokenizer:
    """Mimics an HF tokenizer whose encode() adds BOS by default."""

    bos_token_id = 999
    eos_token_id = 998

    def encode(self, text, add_special_tokens=True):
        ids = list(text.encode("utf-8"))
        return [self.bos_token_id] + ids if add_special_tokens else ids


def test_driver_tokenization_contract():
    # The run.py wiring path: tokenize_fn_for must strip the per-segment
    # BOS the HF default would stamp, and the dataset adds exactly one
    # BOS plus a supervised EOS per assistant segment. Run 1's driver
    # did neither (its dataset call passed no ids and wrapped plain
    # encode), reproducing the defect PR #4 fixed at the dataset level.
    from ginobili import tokenize_fn_for
    tok = _FakeHFTokenizer()
    assert 999 not in tokenize_fn_for(tok)("hello")
    ds = GinobiliDataset(RECORDS, tokenize_fn_for(tok),
                         bos_id=tok.bos_token_id, eos_id=tok.eos_token_id)
    ex = ds[0]
    assert ex["input_ids"][0] == 999
    assert ex["input_ids"].count(999) == 1
    assert ex["input_ids"].count(998) == 1  # one assistant segment
    assert ex["labels"][-1] == 998  # record ends on the supervised EOS


def test_truncation_never_strands_eos():
    # A record that overflows max_len mid-way must truncate at a segment
    # boundary: the last included assistant segment keeps its EOS, and
    # no partial later segment leaks in.
    from ginobili.data import render_record
    rec = {"id": "t-trunc", "teacher": "Muse", "experts": ["Abacus"],
           "domain": "mathematics", "language": "en", "type": "chat",
           "difficulty": 1, "grade": None,
           "messages": [{"role": "user", "content": "q1"},
                        {"role": "assistant", "content": "a1"},
                        {"role": "user", "content": "q2"},
                        {"role": "assistant", "content": "a2 " * 40}]}
    segs = render_record(rec)
    fit = sum(len(byte_tokenize(t)) for t, _ in segs[:2]) + 1  # + EOS
    ds = GinobiliDataset([rec], byte_tokenize, max_len=fit, eos_id=257)
    ex = ds[0]
    assert len(ex["input_ids"]) == fit
    assert ex["input_ids"][-1] == 257 and ex["labels"][-1] == 257
    text = bytes(t for t in ex["input_ids"] if t < 256).decode("utf-8")
    assert "a1" in text and "q2" not in text


def test_truncation_is_counted_and_logged(capsys):
    # The segment-boundary cut above must never be silent: the dataset
    # counts every record that lost segments and logs the count at
    # build time, so the operator sees it before training starts.
    # Run 1's truncation counted and logged nothing.
    from ginobili.data import render_record
    rec = {"id": "t-trunc", "teacher": "Muse", "experts": ["Abacus"],
           "domain": "mathematics", "language": "en", "type": "chat",
           "difficulty": 1, "grade": None,
           "messages": [{"role": "user", "content": "q1"},
                        {"role": "assistant", "content": "a1"},
                        {"role": "user", "content": "q2"},
                        {"role": "assistant", "content": "a2 " * 40}]}
    segs = render_record(rec)
    fit = sum(len(byte_tokenize(t)) for t, _ in segs[:2]) + 1  # + EOS
    ds = GinobiliDataset([rec], byte_tokenize, max_len=fit, eos_id=257)
    assert ds.truncated_records == 1
    out = capsys.readouterr().out
    assert "1 of 1 records truncated" in out
    full = GinobiliDataset(RECORDS, byte_tokenize, bos_id=256, eos_id=257)
    assert full.truncated_records == 0


def _long_record():
    return {"id": "t-split", "teacher": "Muse", "experts": ["Abacus"],
            "domain": "mathematics", "language": "en", "type": "chat",
            "difficulty": 1, "grade": None,
            "messages": [{"role": "user", "content": "q1"},
                         {"role": "assistant", "content": "a1"},
                         {"role": "user", "content": "q2"},
                         {"role": "assistant", "content": "a2"},
                         {"role": "user", "content": "q3"},
                         {"role": "assistant", "content": "a3"}]}


def test_overlong_record_splits_without_dropping_segments():
    # An over-long record is split at segment boundaries into multiple
    # examples; concatenating the emitted examples' segments in order
    # reproduces the full untruncated segment sequence -- nothing
    # dropped, nothing duplicated. (The pre-split behavior dropped
    # every segment past the cut, including final assistant spans.)
    from ginobili.data import render_record
    rec = _long_record()
    segs = render_record(rec)
    seg_lens = [len(byte_tokenize(t)) + (1 if is_asst else 0)
                for t, is_asst in segs]
    max_len = 1 + seg_lens[0] + seg_lens[1] + seg_lens[2]  # BOS + 3 segs
    ds = GinobiliDataset([rec], byte_tokenize, max_len=max_len,
                         bos_id=256, eos_id=257)
    assert len(ds) > 1
    assert ds.split_records == 1 and ds.truncated_records == 1
    assert ds.hard_cut_segments == 0
    # Rebuild the record's full id/label streams from the examples:
    # strip each example's BOS stamp, concatenate in order.
    ids = [t for ex in ds.examples for t in ex["input_ids"][1:]]
    labels = [t for ex in ds.examples for t in ex["labels"][1:]]
    full_ids, full_labels = [], []
    for text, is_assistant in segs:
        seg = byte_tokenize(text)
        seg_labels = list(seg) if is_assistant else [-100] * len(seg)
        if is_assistant:
            seg = seg + [257]
            seg_labels = seg_labels + [257]
        full_ids += seg
        full_labels += seg_labels
    assert ids == full_ids and labels == full_labels
    for ex in ds.examples:
        assert len(ex["input_ids"]) <= max_len
        assert ex["input_ids"][0] == 256
        assert ex["input_ids"].count(256) == 1  # exactly one BOS each
        assert ex["expert_target"].tolist() == ds[0]["expert_target"].tolist()


def test_split_examples_keep_supervised_eos_on_assistant_segments():
    # Every assistant segment inside every emitted example still ends
    # with its supervised EOS: splitting must not strand a span.
    from ginobili.data import render_record
    rec = _long_record()
    segs = render_record(rec)
    seg_lens = [len(byte_tokenize(t)) + (1 if is_asst else 0)
                for t, is_asst in segs]
    max_len = 1 + seg_lens[0] + seg_lens[1]  # only one turn per example
    ds = GinobiliDataset([rec], byte_tokenize, max_len=max_len,
                         bos_id=256, eos_id=257)
    assert len(ds) == 3
    for ex in ds.examples:
        assert ex["input_ids"][-1] == 257 and ex["labels"][-1] == 257
        assert ex["input_ids"].count(257) == 1  # one assistant segment


def test_fitting_record_is_byte_identical_to_unsplit():
    # Regression control: a record that fits within max_len yields
    # exactly one example, identical to the pre-split behavior.
    rec = _long_record()
    ds = GinobiliDataset([rec], byte_tokenize, bos_id=256, eos_id=257)
    assert len(ds) == 1
    assert ds.split_records == 0 and ds.truncated_records == 0
    from ginobili.data import render_record
    ids, labels = [256], [-100]
    for text, is_assistant in render_record(rec):
        seg = byte_tokenize(text)
        seg_labels = list(seg) if is_assistant else [-100] * len(seg)
        if is_assistant:
            seg = seg + [257]
            seg_labels = seg_labels + [257]
        ids += seg
        labels += seg_labels
    assert ds[0]["input_ids"] == ids and ds[0]["labels"] == labels


def test_single_overlong_segment_is_hard_cut_and_counted(capsys):
    # The one remaining loss: a single segment longer than max_len by
    # itself is hard-cut to the limit and counted distinctly, while
    # the record's other segments are still emitted whole.
    rec = {"id": "t-hard", "teacher": "Muse", "experts": ["Abacus"],
           "domain": "mathematics", "language": "en", "type": "chat",
           "difficulty": 1, "grade": None,
           "messages": [{"role": "user", "content": "x" * 100},
                        {"role": "assistant", "content": "done"}]}
    ds = GinobiliDataset([rec], byte_tokenize, max_len=40,
                         bos_id=256, eos_id=257)
    assert ds.hard_cut_segments == 1
    assert len(ds) == 2
    assert len(ds[0]["input_ids"]) == 40  # BOS + hard-cut segment
    assert ds[1]["input_ids"][-1] == 257 and ds[1]["labels"][-1] == 257
    out = capsys.readouterr().out
    assert "1 segments hard-cut" in out
    assert "1 records split" in out
