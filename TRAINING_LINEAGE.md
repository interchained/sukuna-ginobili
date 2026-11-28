# Imagine Training Lineage

Current training plan:

- **Teacher:** `deepseek-ai/deepseek-coder-6.7b-instruct`
- **Truth authority:** NEDB-ENGINE L0-L4 execution gate
- **Student/base:** `deepseek-ai/deepseek-coder-1.3b-instruct`
- **Final model:** Imagine

## Teacher forge

```bash
mkdir -p corpus

python scripts/forge_teacher.py \
  --teacher deepseek-ai/deepseek-coder-6.7b-instruct \
  --out corpus/sql_train.jsonl \
  --rejects corpus/sql_rejects.jsonl
```

## Identity curriculum

```bash
python scripts/make_identity.py \
  --out corpus/identity.jsonl
```

## Merge corpus

```bash
python scripts/merge_corpus.py \
  --out corpus/imagine_train.jsonl \
  corpus/sql_train.jsonl \
  corpus/identity.jsonl
```

## Train Imagine

```bash
bash scripts/train_imagine.sh
```

The teacher proposes candidate SQL, but only examples accepted by the NEDB-ENGINE execution gate are admitted to the training corpus.

## Ginobili layer: Imagine v13 rebranded (2026-11-28)

The Imagine v13 corpus joins the Ginobili corpus as its own layer,
`corpus/imagine-v13/`, teacher tag `imagine-v13` — per Mark's decisions of
2026-11-28: Imagine is rebranded to Ginobili, and identity training lives in
the sidecar (expert side), never in the (stock, untouched) base.

Additive tranche banked: 45,990 source rows (tooluse 26,280 + discrimination
19,710, from `~/workspace/sukuna-imagine-v13-corpus/`) -> 10,205 records after
exact-duplicate removal, via `scripts/transform_v13_layer.py` (rebrand with
verb guard, system fold, documented tagging rules). Validator: 0 errors;
cross-layer prompt overlap vs the 32,100 teacher records: 0.

Pending: the v12 base families (identity 43,362 / protocol 26,280 /
sql 61,758) are not on this VM — they live on the training box as
`corpus/v12_train.jsonl`. When supplied, the same transform command (in the
layer README) produces the full 177,390-row layer. Training-mix ratio
between this layer and the three teachers' corpora is Mark's separate call.
