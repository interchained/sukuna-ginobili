#!/usr/bin/env python3
"""transform_v13_layer.py — build the Ginobili corpus layer from Imagine v13.

Reads v13 source JSONL files (records of the form
``{"messages": [...], "meta": {"kind": ...}}``) and writes Ginobili standard
records (id/teacher/experts/domain/language/type/difficulty/messages/grade)
with teacher ``imagine-v13``, chunked into 1,000-record files.

Mechanical conformance transforms ONLY (content is never edited for quality):
- the Imagine -> Ginobili rebrand, applied where "Imagine" names the model /
  persona, never where it is the ordinary verb (see ``rebrand_text``);
- system messages are folded into the head of the first user message
  (Ginobili records carry no system message; content preserved verbatim);
- exact duplicates (identical messages arrays, i.e. identical training
  content) are removed, first occurrence kept, and counted in the report;
- experts / domain / type / difficulty / language are assigned by the
  documented deterministic rules in this file (see README of the layer).

Usage:
  python scripts/transform_v13_layer.py \
      --source ~/workspace/sukuna-imagine-v13-corpus/v13_tooluse.jsonl \
      --source ~/workspace/sukuna-imagine-v13-corpus/v13_discrimination.jsonl \
      --out-dir corpus/imagine-v13 --report transform-report.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

TEACHER = "imagine-v13"
CHUNK = 1000

# ---------------------------------------------------------------- rebrand
_VERB_NEXT = {
    "a", "an", "the", "you", "that", "if", "this", "there", "it", "we",
    "he", "she", "they", "one", "what", "how", "when", "all", "being",
}
_SENT_START = re.compile(r"(^|[.!?]\s+|\n\s*)Imagine(\s+)(\w+)")


def rebrand_text(text: str, stats: Counter) -> str:
    """Replace model-name 'Imagine' with 'Ginobili'; keep the verb.

    Rules: 'Imagine's' (possessive of the name) always rebrands. A bare
    'Imagine' rebrands unless it is the sentence-initial imperative verb,
    detected as sentence start + a following determiner/pronoun/relative
    word ('Imagine a table...', 'Imagine you are...'). Skips are counted.
    """
    text, n = re.subn(r"\bImagine's\b", "Ginobili's", text)
    stats["rebrand_possessive"] += n

    def _sub(m: re.Match) -> str:
        nxt = m.group(3).lower()
        if nxt in _VERB_NEXT:
            stats["rebrand_verb_skipped"] += 1
            return m.group(0)
        stats["rebrand_name"] += 1
        return f"{m.group(1)}Ginobili{m.group(2)}{m.group(3)}"

    text = _SENT_START.sub(_sub, text)
    # Non-sentence-initial bare name uses: 'are/is/am/as/named/called
    # Imagine', 'Imagine is/was/built/...', trailing references.
    text, n = re.subn(
        r"\b(are|is|am|was|as|named|called|meet) Imagine\b",
        lambda m: f"{m.group(1)} Ginobili", text)
    stats["rebrand_name"] += n
    text, n = re.subn(r"\bImagine(?=\s+(?:is|was|built|runs|can|will|does)\b)",
                      "Ginobili", text)
    stats["rebrand_name"] += n
    text, n = re.subn(r"\bImagine(?=[,.]\s*$)", "Ginobili", text, flags=re.M)
    stats["rebrand_name"] += n
    return text


# ---------------------------------------------------------------- helpers
def final_sentinel(content: str) -> str:
    m = re.match(r"\s*<<<([A-Z_]+)>>>", content)
    return m.group(1) if m else "PLAIN"


def fold_system(messages: list[dict]) -> list[dict]:
    """Fold leading system message(s) into the first user message."""
    sys_parts = [m["content"] for m in messages if m["role"] == "system"]
    rest = [m for m in messages if m["role"] != "system"]
    if not sys_parts:
        return rest
    out = []
    folded = False
    for m in rest:
        if not folded and m["role"] == "user":
            out.append({"role": "user",
                        "content": "\n\n".join(sys_parts + [m["content"]])})
            folded = True
        else:
            out.append(m)
    return out


def classify(rec: dict, messages: list[dict]) -> tuple[str, str, list[str]]:
    """Return (domain, type, experts) by the documented rule table."""
    meta = rec.get("meta") or {}
    kind = meta.get("kind") or ""
    category = (meta.get("category") or "")
    sentinel = final_sentinel(messages[-1]["content"])
    if kind == "identity":
        return "identity", "chat", ["Hearth", "Prism"]
    if kind == "protocol":
        return "protocol", "structured", ["Operator", "Syntax"]
    if kind == "discrimination":
        return "discrimination", "structured", ["Sentinel", "Syntax"]
    if kind == "temporal":
        return "sql", "structured", ["Syntax", "Abacus"]
    if kind == "tool-protocol":
        if "security" in category or "authorization" in category:
            return "tool-protocol", "structured", ["Operator", "Sentinel"]
        return "tool-protocol", "structured", ["Operator", "Syntax"]
    # tool-use (builder) and sql kinds, and anything else: by final form.
    if sentinel == "TOOL_CALL":
        return "tool-protocol", "structured", ["Operator", "Syntax"]
    if kind in ("tool-use", "sql", ""):
        return "sql", "structured", ["Syntax", "Ledger"]
    return "sql", "structured", ["Syntax"]  # documented default


_BASE_DIFFICULTY = {
    "identity": 2, "protocol": 2, "sql": 3, "tool-use": 2,
    "temporal": 3, "tool-protocol": 3, "discrimination": 3,
}


def difficulty(rec: dict, messages: list[dict]) -> int:
    kind = (rec.get("meta") or {}).get("kind") or ""
    d = _BASE_DIFFICULTY.get(kind, 2)
    final = messages[-1]["content"]
    if re.search(r"\bJOIN\b", final) or final.count("SELECT") > 1 \
            or re.search(r"\bOVER\s*\(", final):
        d += 1
    user = next((m["content"] for m in messages if m["role"] == "user"), "")
    if len(user) > 600:
        d += 1
    return max(1, min(5, d))


_LANG_HINTS = [
    ("zh", re.compile(r"[\u4e00-\u9fff]")),
    ("ja", re.compile(r"[\u3040-\u30ff]")),
    ("ko", re.compile(r"[\uac00-\ud7af]")),
    ("ar", re.compile(r"[\u0600-\u06ff]")),
    ("hi", re.compile(r"[\u0900-\u097f]")),
    ("ru", re.compile(r"[\u0400-\u04ff]")),
]


def language(messages: list[dict]) -> str:
    user = next((m["content"] for m in messages if m["role"] == "user"), "")
    for code, rx in _LANG_HINTS:
        if rx.search(user):
            return code
    return "en"


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", action="append", required=True,
                    help="v13 source JSONL (repeatable, order preserved)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report", default=None, help="write JSON report here")
    a = ap.parse_args()

    stats: Counter = Counter()
    seen: set[str] = set()
    out_records: list[dict] = []
    for src in a.source:
        for line in open(src, encoding="utf-8"):
            if not line.strip():
                continue
            rec = json.loads(line)
            stats["source_rows"] += 1
            stats[f"source_kind_{(rec.get('meta') or {}).get('kind')}"] += 1
            msgs = [{"role": m["role"],
                     "content": rebrand_text(m["content"], stats)}
                    for m in rec["messages"]]
            msgs = fold_system(msgs)
            key = hashlib.sha256(
                json.dumps(msgs, sort_keys=True).encode()).hexdigest()
            if key in seen:
                stats["exact_duplicates_removed"] += 1
                continue
            seen.add(key)
            domain, typ, experts = classify(rec, msgs)
            if experts == ["Syntax"] and domain == "sql" \
                    and (rec.get("meta") or {}).get("kind") not in \
                    ("tool-use", "sql", ""):
                stats["default_tag_rule"] += 1
            out_records.append({
                "id": "",  # assigned after dedupe, below
                "teacher": TEACHER,
                "experts": experts,
                "domain": domain,
                "language": language(msgs),
                "type": typ,
                "difficulty": difficulty(rec, msgs),
                "messages": msgs,
                "grade": None,
                "_kind": (rec.get("meta") or {}).get("kind"),
            })
    for i, r in enumerate(out_records, 1):
        r["id"] = f"v13-{i:06d}"
    stats["banked_records"] = len(out_records)
    stats["experts"] = dict(Counter(e for r in out_records for e in r["experts"]))
    stats["domains"] = dict(Counter(r["domain"] for r in out_records))
    stats["difficulty"] = dict(Counter(r["difficulty"] for r in out_records))
    stats["languages"] = dict(Counter(r["language"] for r in out_records))

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("imagine-v13-*.jsonl"):
        old.unlink()
    for start in range(0, len(out_records), CHUNK):
        chunk = out_records[start:start + CHUNK]
        name = f"imagine-v13-{start // CHUNK + 1:03d}.jsonl"
        with open(out_dir / name, "w", encoding="utf-8") as fh:
            for r in chunk:
                fh.write(json.dumps(
                    {k: v for k, v in r.items() if not k.startswith("_")},
                    ensure_ascii=False) + "\n")
    report = {k: v for k, v in sorted(stats.items())}
    print(json.dumps(report, indent=2))
    if a.report:
        Path(a.report).write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
