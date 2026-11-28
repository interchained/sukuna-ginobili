# Imagine Training Lineage

## Ginobili graft stack (2026-11-28, branch `complete-training-stack`)

The Ginobili training stack was completed on top of the locked v1 architecture
(frozen Llama-3.1-8B-Instruct + 12 grafted micro-experts/layer, top-6, zero-init
output projections):

- **Loader** (`ginobili/model.py`): grafts any HF Llama, verifies the trainable
  set is banks+routers only, and fingerprints the frozen base
  (`base_weights_hash`, SHA-256 over non-bank params) for pack binding.
- **Gates** (`ginobili/gates.py`): Gate 0 exact-zero logit identity vs stock;
  Gate 1 awakening from `expert_weight_movement`; Gate 2 per-expert ablation
  (forward-hook zeroing, no weight mutation — identity is earned per expert);
  Gate 3 collaboration (k=6 vs k=1 loss); Gate 4 context endurance (loss across
  increasing context lengths). All return structured verdict dicts.
- **Driver** (`ginobili/run.py`): epochs over corpus JSONL dirs, AdamW +
  warmup/cosine LR, per-step k sampling, JSONL + live progress logging.
- **Checkpoints** (`ginobili/shards.py`): per-expert shards — one file per named
  expert with its cross-layer tensors, router rows, and optimizer slice, plus a
  hashed run manifest. Resume restores any subset; rolling back one expert
  leaves the others bit-identical.
- **Expert pack** (`ginobili/pack.py`, `docs/PACK_FORMAT.md`): the sidecar
  artifact. A pack holds only bank+router tensors + a manifest binding it to a
  base model id and base weights hash; loading refuses a mismatched base.
  Packs assemble from a live model or directly from checkpoint shards, and may
  include a subset of experts (e.g. only Gate 2 earners); absent experts are
  masked and routing renormalizes over the experts present.
  `scripts/export_pack_gguf.py` writes the pack as GGUF using the llama.cpp
  ginobili architecture's tensor names (`blk.{L}.ffn_gate_inp`,
  `ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`) and `ginobili.*` metadata.
  Known caveat, documented in PACK_FORMAT.md: llama.cpp's MoE path renormalizes
  selected expert weights while the PyTorch spec sums raw softmax
  probabilities — a trainer/runtime parity item to settle before V100 serving.
- **Tests**: 36 new tests (92 total runnable) cover the loader, all five gates,
  shard round-trip/rollback, driver resume continuity, pack round-trips
  (full + subset), GGUF read-back, and a parity test of the graft forward
  against an independent implementation of the documented math.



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
