"""Corpus loading for the Ginobili standard JSONL shape.

Renders each record's messages into one training sequence with
assistant-span loss masking (inherited from Sukuna-Imagine): loss applies
to assistant text and assistant tool calls, never to user or tool content.

Rendering is segment-wise: each message becomes one segment, tokenized
separately and concatenated. With BPE tokenizers this can differ from
whole-text tokenization at segment boundaries; acceptable for v1 and
identical in spirit to the legacy trainer's packing.

The `tokenize` callable must NOT add special tokens (for HF tokenizers,
wrap with add_special_tokens=False). Special tokens are the dataset's
job: one BOS at the start of the record when `bos_id` is given, and a
supervised EOS after every assistant segment when `eos_id` is given, so
the model learns to end its turns. Run 1 shipped with neither, which
left the model with a BOS per segment and no stop behavior at all.
"""
import json

import torch
from torch.utils.data import Dataset

EXPERTS = ["Abacus", "Vector", "Syntax", "Circuit", "Ledger", "Empiric",
           "Polyglot", "Prism", "Hearth", "Operator", "Atlas", "Sentinel"]
EXPERT_INDEX = {name: i for i, name in enumerate(EXPERTS)}

_ROLE_OPEN = {"user": "<|user|>\n", "assistant": "<|assistant|>\n",
              "tool": "<|tool|>\n", "system": "<|system|>\n"}


def load_corpus(path: str) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def render_record(record: dict) -> list[tuple[str, bool]]:
    """Return (segment_text, is_assistant) pairs for one record."""
    segments = []
    for msg in record["messages"]:
        if "tool_call" in msg:
            call = msg["tool_call"]
            body = "<tool_call>" + json.dumps(
                {"name": call["name"], "arguments": call["arguments"]},
                ensure_ascii=False) + "</tool_call>"
            segments.append((_ROLE_OPEN["assistant"] + body + "\n", True))
        elif msg["role"] == "tool":
            segments.append((_ROLE_OPEN["tool"] + str(msg["content"]) + "\n", False))
        else:
            role = msg["role"]
            segments.append((_ROLE_OPEN[role] + str(msg["content"]) + "\n",
                             role == "assistant"))
    return segments


def expert_target(record: dict) -> torch.Tensor:
    """Multi-hot routing target over the 12 experts from the record's tags."""
    target = torch.zeros(len(EXPERTS))
    for name in record.get("experts", []):
        if name in EXPERT_INDEX:
            target[EXPERT_INDEX[name]] = 1.0
    return target


def tokenize_fn_for(tokenizer):
    """Build a special-token-free tokenize callable for a tokenizer.

    Accepts an HF-style tokenizer (uses encode with
    add_special_tokens=False, so no per-segment BOS) or a plain callable
    (used as-is). Special tokens are the dataset's job, never the
    tokenizer's: run 1's driver wrapped plain `tokenizer.encode`, which
    stamped a BOS at the start of every segment.
    """
    if hasattr(tokenizer, "encode"):
        def _tok(text: str):
            try:
                return list(tokenizer.encode(text, add_special_tokens=False))
            except TypeError:
                return list(tokenizer.encode(text))
        return _tok
    if callable(tokenizer):
        return tokenizer
    raise TypeError("tokenizer must be callable or expose .encode(text)")


class GinobiliDataset(Dataset):
    """Tokenizes rendered records; `tokenize` maps text -> list[int].

    `tokenize` must not add special tokens (see tokenize_fn_for). When
    `bos_id` is given, one BOS opens the record (masked from the loss).
    When `eos_id` is given, a supervised EOS closes every assistant
    segment, teaching the model to end its turns.

    A record whose segments exceed `max_len` is SPLIT at segment
    boundaries into multiple examples instead of losing its tail:
    every segment appears in exactly one emitted example, in order,
    each example carries the single BOS stamp, and every assistant
    segment keeps its supervised EOS, so training never sees an
    unterminated assistant span. The single remaining loss is a
    segment longer than max_len by itself, which is hard-cut.
    Overflow is counted (`truncated_records`, `split_records`,
    `hard_cut_segments`) and logged at build time -- run 1's cuts
    were silent, and its dropped tails were invisible.
    """

    def __init__(self, records: list[dict], tokenize, max_len: int = 2048,
                 bos_id: int = None, eos_id: int = None):
        self.examples = []
        self.truncated_records = 0
        self.split_records = 0
        self.hard_cut_segments = 0
        split_examples = 0
        for record in records:
            chunks = []
            for text, is_assistant in render_record(record):
                seg = tokenize(text)
                seg_labels = list(seg) if is_assistant else [-100] * len(seg)
                if is_assistant and eos_id is not None:
                    seg = seg + [eos_id]
                    seg_labels = seg_labels + [eos_id]
                chunks.append((seg, seg_labels))
            limit = max_len - (1 if bos_id is not None else 0)
            target = expert_target(record)
            packed = []
            ids, labels = [], []
            hard_cut = False
            for seg, seg_labels in chunks:
                if len(seg) > limit:
                    if ids:
                        packed.append((ids, labels))
                        ids, labels = [], []
                    packed.append((seg[:limit], seg_labels[:limit]))
                    self.hard_cut_segments += 1
                    hard_cut = True
                    continue
                if ids and len(ids) + len(seg) > limit:
                    packed.append((ids, labels))
                    ids, labels = [], []
                ids.extend(seg)
                labels.extend(seg_labels)
            if ids or not packed:
                packed.append((ids, labels))
            if len(packed) > 1:
                self.split_records += 1
            if len(packed) > 1 or hard_cut:
                self.truncated_records += 1
                split_examples += len(packed)
            for ex_ids, ex_labels in packed:
                if bos_id is not None:
                    ex_ids = [bos_id] + ex_ids
                    ex_labels = [-100] + ex_labels
                self.examples.append({
                    "input_ids": ex_ids,
                    "labels": ex_labels,
                    "expert_target": target,
                })
        if self.truncated_records:
            print(f"[dataset] {self.truncated_records} of {len(records)} "
                  f"records truncated at max_len={max_len} "
                  f"(split at segment boundaries into {split_examples} "
                  f"examples, {self.split_records} records split, "
                  f"{self.hard_cut_segments} segments hard-cut; no "
                  f"segments dropped)", flush=True)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        return self.examples[i]


def collate(batch: list[dict], pad_id: int = 0) -> dict:
    maxlen = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, targets = [], [], []
    for b in batch:
        n = len(b["input_ids"])
        pad = maxlen - n
        input_ids.append(b["input_ids"] + [pad_id] * pad)
        labels.append(b["labels"] + [-100] * pad)
        targets.append(b["expert_target"])
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "expert_targets": torch.stack(targets),
    }
