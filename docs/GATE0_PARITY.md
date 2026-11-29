# Gate 0 Parity Harness

Gate 0 is permanent infrastructure for the Sukuna family: *train what we
serve, serve what we train.* The original Gate 0 check
(`scripts/gate0_identity.py`, `ginobili.gates.gate0_identity`) proves a
freshly grafted model is bit-identical to its stock backbone. This
harness **extends** Gate 0 along the serving path — it does not replace
the identity check, and that check is untouched.

## What it isolates

Teacher-forced on **identical tokenized inputs**, the same model is
compared across three implementations:

| Side | Implementation | Produced by |
|------|----------------|-------------|
| A | PyTorch checkpoint, fixed k, eval mode | this repo (`dump-a`) |
| B | Unquantized GGUF in llama.cpp | runtime machine (HashFactory) |
| C | Quantized GGUF, production config | runtime machine (HashFactory) |

- **A→B measures implementation correctness** — the GGUF export and the
  llama.cpp graph (including the Ginobili sidecar) compute the same
  function as the trainer.
- **B→C measures the quantization effect** — what the production
  quantization costs, isolated from any implementation drift.

Each pair is reported against a configurable tolerance table with a
PASS / FAIL / INVALID verdict (Article II taxonomy): INVALID means the
comparison itself is not evidence (different inputs, missing logits, or
evidence the tolerance table requires is absent) — never a quiet FAIL.

## Metrics

Computed at identical token positions, per pair:

- max abs logit error, logit RMSE, per-position cosine similarity
- KL divergence (reference ∥ other), top-1 and top-5 agreement
- EOT probability error (token 128009, `<|eot_id|>` for Llama-3.1)
- per-layer residual-norm error, and the **first divergence layer**
  (the earliest layer whose residual norms breach tolerance — where to
  start looking)
- selected expert-ID agreement (with the mismatching
  layer/position list) and selected softmax-mass error, where a dump
  carries routing evidence

Tolerances are **empirical per precision**, not theoretical: presets
`strict`, `bf16`, `q8_0`, `q4_k_m` ship in `ginobili/parity.py`
(`TOLERANCE_PRESETS`) as starting points to be tightened or loosened
from measured runs. Bitwise equality is not required anywhere in this
harness.

## The dump contract

Every side produces one `.npz` file:

- `meta_json`: JSON — `format` (`ginobili-parity-dump`), `version`,
  `side`, `label`, `source` (checkpoint path / GGUF name / runtime
  revision), `k`, `eot_id`, `seq_len`, `vocab_size`, `num_layers`.
- `input_ids` int64 `[T]` — the one sequence all sides are
  teacher-forced on. Comparisons between dumps with different
  `input_ids` are INVALID by construction.
- `logits` float32 `[T, V]`.
- Optional: `eot_prob` float32 `[T]`; `residual_norms` float32
  `[L, T]` (residual-stream L2 norm after each decoder layer);
  `expert_ids` int32 `[L, T, K]` (selected experts, `-1`-padded past
  the per-position k) with `expert_probs` float32 `[L, T, K]` (raw
  softmax probabilities aligned with the ids; selected mass is their
  sum over valid slots).

A llama.cpp-side producer for B/C runs the GGUF teacher-forced on the
same `input_ids` and writes the same arrays — logits at minimum,
routing/residual arrays when the runtime build exposes them. Evidence
a side does not carry is listed as **missing evidence** in the report,
never silently skipped; a tolerance table can promote a missing class
to INVALID (`require_routing`, `require_residual_norms`).

## Running it (manual tool)

```bash
# A dump from a checkpoint on any machine with the repo + weights:
python scripts/parity_check.py dump-a --model <hf-path-or-dir> \
    --checkpoint <weights.pt> --tokens 128000,9906,25,3186 \
    --out a.npz

# CPU smoke (tiny random model):
python scripts/parity_check.py dump-a --tiny --out a.npz

# Compare, once B/C dumps exist from the runtime machine:
python scripts/parity_check.py compare --a a.npz --b b.npz --c c.npz \
    --preset-ab strict --preset-bc q4_k_m --out report.json
```

Exit codes: `0` PASS, `1` FAIL, `2` INVALID. `--tolerances-json`
overrides individual limits per pair
(`{"A->B": {...}, "B->C": {...}, "shared": {...}}`).

The A side pins fixed k via the banks' `force_top_k` for the forward
and refuses to run if adaptive widening is enabled
(`widen_threshold != 0`): a widened forward is not the fixed-k function
the runtime serves, and its routing evidence would not be comparable.

## What is tested where

The comparison engine and dump IO are fixture-tested in this repo
(`tests/test_gate0_parity_harness.py`), including an A-side smoke run
on the tiny grafted model. Real B/C numbers require llama.cpp and the
exported GGUFs on the runtime machine; no A/B/C result is claimed until
those dumps exist and the comparison has actually been run on them.
