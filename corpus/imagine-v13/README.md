# corpus/imagine-v13 — the Imagine v13 layer, rebranded for Ginobili

Teacher tag: `imagine-v13` · IDs: `v13-000001` … · Status: **additive tranche
banked; base families pending** (see "What is NOT here yet").

## What this layer is

The Imagine v13 corpus, transformed into the Ginobili standard record shape
by `scripts/transform_v13_layer.py`, as its own corpus layer. It never
overwrites or renumbers the teacher batches (claude/oracle/grok 001–288).
Per Mark's 2026-11-28 decisions: Imagine is rebranded to Ginobili, and the
identity training lives in the sidecar (expert side) — this layer is that
identity/capability data, honestly tagged with its own teacher lineage.

## Source

`~/workspace/sukuna-imagine-v13-corpus/` (the v13 bundle built 2026-10-31):

- `v13_tooluse.jsonl` — 26,280 rows (builder 20,000 + temporal 4,000 +
  tool-protocol 2,280)
- `v13_discrimination.jsonl` — 19,710 rows (sql 9,850 / tool 6,572 / chain 3,288)

## Counts, source → banked

| stage | records |
|---|---|
| source rows | 45,990 |
| exact duplicates removed (identical messages = identical training content; first occurrence kept) | −35,785 |
| **banked** | **10,205** |

Duplication is a property of the source corpus, not of the transform: only
10,205 unique conversations exist in the 45,990 rows (2,535 repeated groups;
the largest is one products-table Q&A repeated 750 times under different meta
stamps; 21,187 excess rows are identical even including meta). Near-duplicates
were **not** removed.

Banked mix — domains: sql 5,605 · discrimination 3,913 · tool-protocol 687.
Experts: Syntax 10,205 · Ledger 3,705 · Sentinel 3,913 · Abacus 1,900 ·
Operator 687. Difficulty: 2 → 3,706 · 3 → 2,073 · 4 → 4,426. Language: en
10,205. Files: `imagine-v13-001.jsonl` … `imagine-v13-011.jsonl` (1,000/file).

## Transforms applied (mechanical conformance only)

1. **Rebrand** — "Imagine" as the model's name → "Ginobili" (incl. possessive
   "Imagine's" → "Ginobili's"), with a verb guard for ordinary uses of
   "imagine". In this tranche every occurrence (45,990) sat in a system
   persona line ("You are Imagine, a text-to-SQL assistant built by
   Interchained" / "You are Imagine's PostgreSQL compiler"). Post-transform
   scan: **0** leftover capitalised "Imagine"; random-50 sample verification:
   50/50 carry a correct Ginobili persona line.
2. **System fold** — Ginobili records carry no system message, so the system
   contract is prepended verbatim to the first user message (blank-line join).
3. **Shape** — teacher `imagine-v13`; grade null; type `structured` for all
   additive records (their outputs are sentinel-block contracts — SQL /
   TOOL_CALL / UNANSWERABLE / CLARIFY / plain data answers; the text
   `<<<TOOL_CALL>>>` blocks are not Ginobili key-form tool calls and no
   faithful `tool_trajectory` conversion exists). Domain, experts, difficulty
   and language are assigned by the deterministic rules documented in
   `scripts/transform_v13_layer.py` (identity records, when the base lands,
   tag `[Hearth, Prism]` and type `chat`).

## Validation

- `tools/validate_corpus.py corpus/imagine-v13` → **10,205 records, 0 errors**
  (the validator's teacher set was extended with `imagine-v13` in the same
  change; teacher batches are unaffected).
- Cross-layer overlap vs the counted 32,100 teacher records: **0** prompt
  collisions.
- Diversity gates written for teacher batches do **not** pass on this layer,
  and are reported rather than repaired: unique prompts 37.7%, unique finals
  65.5%, median final 113 chars, 4 prompt families above 5% (largest 7.2% —
  the same question across many schema variants). This is a templated forge
  corpus; weigh it accordingly in the training mix.

## What is NOT here yet

The v12 base families — **identity 43,362 / protocol 26,280 / sql 61,758**
(131,400 rows) — are not on this VM; they live on the training box / HF-side
storage (`corpus/v12_train.jsonl`, see the bundle's TRAINING_RUNBOOK.md).
The identity family is the bulk of the rebrand's substance. The moment that
file is supplied, the same command produces the full layer:

```bash
python scripts/transform_v13_layer.py \
    --source corpus/v12_train.jsonl \
    --source ~/workspace/sukuna-imagine-v13-corpus/v13_tooluse.jsonl \
    --source ~/workspace/sukuna-imagine-v13-corpus/v13_discrimination.jsonl \
    --out-dir corpus/imagine-v13 --report transform-report.json
```

(ID assignment restarts from v13-000001 over the combined sources; the
additive-only files in this tranche would be regenerated identically for the
records they share, in source order.)
