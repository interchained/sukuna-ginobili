# Ginobili Expert Pack Format

Version 1. Implemented by `ginobili/pack.py` (save / load / shard
assembly) and `scripts/export_pack_gguf.py` (GGUF sidecar form).

An expert pack is the portable form of a trained Ginobili graft: it
contains **only** the expert-bank tensors (per-layer routers and micro
experts) of a grafted model, bound to one specific frozen base model.
The base model itself is never copied into a pack. A pack is a
sidecar: attach it to the matching stock base and the model gains the
expert branch; detach it and the base is untouched, byte for byte.

## The math

For each decoder layer, with `z` the layer input (post attention /
norm) and `x` the residual stream:

```
y = x + F_frozen(z) + sum_{i in TopK(z)} p_i * E_i(z)
```

- `F_frozen` is the base model's own MLP, frozen, unchanged.
- Each expert is a bias-free SwiGLU MLP:
  `E_i(z) = W_d ( SiLU(W_g z) * (W_u z) )`, with expert intermediate
  size `expert_intermediate` (512 in the locked config).
- Routing: `p = softmax(router(z))` over all experts in the bank.
- Top-k selection: per token, the `k` highest-probability experts are
  selected (default `k = top_k = 6` of 12). Selected experts are
  weighted by their **raw softmax probabilities** — the weights are
  **not** renormalized over the top-k set.
- Adaptive widening: DISABLED in the locked run-2 spec
  (`widen_threshold = 0`): k is fixed per token, identical in the
  trainer, the gates, and the llama.cpp runtime. (Run 1 trained with
  widening at 0.55 while the runtime served fixed k — a train/serve
  skew. The mechanism remains in the code, inert at threshold 0, and
  may only be re-enabled once the runtime implements it and the pack
  carries the threshold.)
- Full court: with `full_court=True`, every expert is selected
  (`k = 12`).

## Pack directory layout

```
<pack_dir>/
    pack.json
    pack.safetensors
```

### pack.json (manifest)

| field | type | meaning |
|---|---|---|
| `format_version` | int | Pack format version. Currently `1`. |
| `base_model_id` | string | Identifier of the frozen base the pack was trained on. |
| `base_weights_hash` | string | Hash of the base model's weights. The base-binding key (below). |
| `arch.num_layers` | int | Number of grafted decoder layers. |
| `arch.hidden_size` | int | Base hidden size. |
| `arch.expert_intermediate` | int | Expert SwiGLU intermediate size. |
| `config` | object | The full `GinobiliConfig` as a dict (`num_experts`, `top_k`, `expert_intermediate`, `full_court_k`, `widen_threshold`, `supervision_boost`, `load_balance_weight`). |
| `experts` | [string] | Names of the experts included in the pack, in canonical `EXPERTS` order (Abacus, Vector, Syntax, Circuit, Ledger, Empiric, Polyglot, Prism, Hearth, Operator, Atlas, Sentinel). |
| `expert_indices` | [int] | Canonical indices of the included experts, parallel to `experts`. |
| `created_by` | string | Always `"sukuna-ginobili"`. |
| `source` | object, optional | Present when assembled from shards: `{"step", "epoch"}` of the source run. |

### pack.safetensors (tensors)

Key naming (chosen for this format; note the pack keys drop the
`model.` / `mlp.` prefixes of the grafted model's state dict):

| key | shape | meaning |
|---|---|---|
| `layers.{L}.bank.router.weight` | `[n_present, hidden]` | Router rows for the included experts only, sliced from the full `[num_experts, hidden]` router and kept in canonical expert order: row `r` belongs to expert `expert_indices[r]`. |
| `layers.{L}.bank.experts.{E}.gate_proj.weight` | `[expert_intermediate, hidden]` | Expert `E`'s gate projection. `E` is the canonical expert index. Only included experts appear. |
| `layers.{L}.bank.experts.{E}.up_proj.weight` | `[expert_intermediate, hidden]` | Expert `E`'s up projection. |
| `layers.{L}.bank.experts.{E}.down_proj.weight` | `[hidden, expert_intermediate]` | Expert `E`'s down projection. |

All tensors are stored in the model's dtype (float32 for CPU-trained
checkpoints). A full pack has all 12 experts per layer; a subset pack
has fewer, and its router tensors are correspondingly narrower.

## Base binding

A pack is only valid for the exact base it was trained against.
`load_pack(model, pack_dir, base_model_id=..., base_weights_hash=...)`
**refuses** (raises `ValueError`) when the manifest's
`base_weights_hash` differs from the expected hash, or when a provided
`base_model_id` differs from the manifest's. Callers must supply the
hash of the base they actually loaded; a pack must never be silently
attached to a different base revision.

## Absent-expert semantics

Loading a subset pack marks every expert **not** in the pack as absent
in every bank (`ExpertBank.absent`, a plain attribute — it is not a
parameter or buffer and does not change the state dict). At inference:

- Absent experts are masked **before** top-k selection: their router
  probabilities are zeroed.
- The remaining probabilities are **renormalized over the present
  experts** (divided by the present mass; if the present mass is zero
  the distribution is left as-is and all contributions are zero).
- Effective `k` is capped at the number of present experts; full court
  over a subset means all *present* experts.
- An absent expert contributes exactly nothing, regardless of the
  weights physically stored in its slot.

With no absent experts, behavior is bit-identical to the unmasked
bank. Note the contrast with ordinary top-k routing: renormalization
happens **only** for absent-expert masking, never over the top-k set.

## Per-expert checkpoint shards (training runs)

The run driver checkpoints one shard per expert so a crashed run can
resume experts independently. A pack can be assembled from a shard
directory with `save_pack_from_shards` — no live model needed.

```
<run_dir>/
    run_manifest.json
    shards/
        Abacus.pt
        Vector.pt
        ...
```

`run_manifest.json`:

```json
{
  "format_version": 1,
  "step": 12000,
  "epoch": 1,
  "config": { "...": "GinobiliConfig as dict" },
  "shards": {
    "Abacus": {"file": "shards/Abacus.pt", "sha256": "<hex>"},
    "...": {}
  }
}
```

Each `shards/<ExpertName>.pt` is a `torch.save` dict:

```python
{
  "expert": "Abacus",          # expert name
  "expert_index": 0,           # canonical index
  "weights": {                 # keys are str(layer_index)
    "0": {
      "gate_proj": Tensor[expert_intermediate, hidden],
      "up_proj":   Tensor[expert_intermediate, hidden],
      "down_proj": Tensor[hidden, expert_intermediate],
      "router_row": Tensor[hidden],   # this expert's router row
    },
    "...": {}
  }
}
```

Shard `sha256` entries, when present in the run manifest, are verified
during assembly. Assembly defaults to all shards present; requesting
an expert with no shard is an error.

## GGUF form (llama.cpp sidecar)

`scripts/export_pack_gguf.py --pack <pack_dir> --out <file.gguf>`
writes a GGUF with `general.architecture = "ginobili"` containing only
the pack tensors, for loading alongside a stock base GGUF
(`llama.cpp --experts-pack`). Tensor names follow the llama.cpp
Ginobili arch (`src/llama-arch.cpp`, `src/models/ginobili.cpp`,
`conversion/ginobili.py`):

| GGUF tensor | shape (torch convention) | source |
|---|---|---|
| `blk.{L}.ffn_gate_inp.weight` | `[n_present, hidden]` | pack router (present rows only) |
| `blk.{L}.ffn_gate_exps.weight` | `[n_present, hidden, expert_intermediate]` | experts' `gate_proj` stacked along a new leading expert dim, in the pack's canonical present order |
| `blk.{L}.ffn_up_exps.weight` | `[n_present, hidden, expert_intermediate]` | experts' `up_proj` stacked likewise |
| `blk.{L}.ffn_down_exps.weight` | `[n_present, expert_intermediate, hidden]` | experts' `down_proj` stacked likewise |

(GGUF stores dimensions in ggml order, i.e. reversed relative to the
torch shapes above; gguf-py performs that reversal. Each expert's
slice in the stacked tensors is the transpose of its `nn.Linear`
weight — ggml layout — which is why the stacked gate/up shape is
`[n_present, hidden, expert_intermediate]` even though a pack's
per-expert `gate_proj.weight` is `[expert_intermediate, hidden]`.)

Metadata:

| key | type | value |
|---|---|---|
| `general.architecture` | string | `"ginobili"` |
| `general.name` | string | `ginobili-expert-pack-<base_model_id>` |
| `ginobili.expert_count` | uint32 | Total experts in the arch, from the manifest config `num_experts` (12 — **not** the number present in a subset pack). |
| `ginobili.expert_used_count` | uint32 | Config `top_k` (6). |
| `ginobili.expert_feed_forward_length` | uint32 | `expert_intermediate`. |
| `ginobili.full_court` | bool | `false` in pack exports (a runtime mode, recorded for the arch KV contract). |
| `ginobili.pack.format_version` | uint32 | Pack format version (1). |
| `ginobili.pack.base_model_id` | string | Manifest base model id. |
| `ginobili.pack.expert_indices` | uint32 array | Canonical indices of the experts present, in tensor stacking order. A runtime must combine this with `expert_count` to know which experts are absent. |
| `llama.block_count` | uint32 | Number of layers. |
| `llama.embedding_length` | uint32 | Hidden size. |

### Runtime parity caveat (known discrepancy)

llama.cpp's Ginobili runtime calls `build_moe_ffn` with **weight
normalization enabled**: the selected experts' weights are
renormalized over the top-k set at inference. The PyTorch reference
(this repo) sums the **raw** softmax probabilities with no top-k
renormalization, per the locked spec above. Numerical outputs of the
GGUF runtime will therefore differ from the PyTorch model whenever the
selected top-k mass is below 1.0 (i.e. almost always). This is a known
discrepancy between the two runtimes, documented here rather than
silently papered over; resolving it means changing one side's math and
is a spec decision, not an export bug. Absent-expert renormalization
(above) is a separate mechanism and applies on the PyTorch side only.
