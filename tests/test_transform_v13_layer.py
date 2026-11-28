"""Tests for scripts/transform_v13_layer.py (v13 -> Ginobili layer)."""
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import transform_v13_layer as T  # noqa: E402

SCRIPT = REPO_ROOT / "scripts" / "transform_v13_layer.py"
PY = sys.executable


def test_rebrand_name_and_possessive():
    s = Counter()
    out = T.rebrand_text("You are Imagine, a text-to-SQL assistant "
                         "built by Interchained.", s)
    assert out.startswith("You are Ginobili,")
    out = T.rebrand_text("You are Imagine's PostgreSQL compiler.", Counter())
    assert out == "You are Ginobili's PostgreSQL compiler."


def test_rebrand_keeps_the_verb():
    s = Counter()
    out = T.rebrand_text("Imagine a table with three columns. "
                         "Imagine you are the DBA.", s)
    assert out.startswith("Imagine a table")
    assert "Imagine you are the DBA" in out
    assert s["rebrand_verb_skipped"] == 2


def test_fold_system_into_first_user():
    msgs = [{"role": "system", "content": "SYS"},
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": "A"}]
    out = T.fold_system(msgs)
    assert out[0] == {"role": "user", "content": "SYS\n\nQ"}
    assert out[-1]["role"] == "assistant"


def test_classify_rules():
    base = {"meta": {"kind": "discrimination"}}
    msgs = [{"role": "user", "content": "q"},
            {"role": "assistant", "content": "<<<SQL>>> SELECT 1 <<<END>>>"}]
    assert T.classify(base, msgs) == (
        "discrimination", "structured", ["Sentinel", "Syntax"])
    ident = {"meta": {"kind": "identity"}}
    assert T.classify(ident, msgs)[1:] == ("chat", ["Hearth", "Prism"])


def _row(kind, user, final, meta_extra=None):
    meta = {"kind": kind}
    if meta_extra:
        meta.update(meta_extra)
    return {"messages": [
        {"role": "system", "content": "You are Imagine, built by Interchained."},
        {"role": "user", "content": user},
        {"role": "assistant", "content": final}], "meta": meta}


def test_end_to_end_dedupe_and_ids(tmp_path):
    rows = [_row("tool-use", "q1", "<<<SQL>>> SELECT 1 <<<END>>>"),
            _row("tool-use", "q1", "<<<SQL>>> SELECT 1 <<<END>>>"),
            _row("discrimination", "q2", "<<<SQL>>> SELECT 2 <<<END>>>")]
    src = tmp_path / "src.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out_dir = tmp_path / "layer"
    r = subprocess.run([PY, str(SCRIPT), "--source", str(src),
                        "--out-dir", str(out_dir)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    report = json.loads(r.stdout)
    assert report["source_rows"] == 3
    assert report["exact_duplicates_removed"] == 1
    assert report["banked_records"] == 2
    recs = [json.loads(l) for l in
            (out_dir / "imagine-v13-001.jsonl").read_text().splitlines()]
    assert [x["id"] for x in recs] == ["v13-000001", "v13-000002"]
    assert all(x["teacher"] == "imagine-v13" for x in recs)
    assert recs[0]["messages"][0]["role"] == "user"
    assert "Ginobili" in recs[0]["messages"][0]["content"]
    assert recs[0]["grade"] is None
