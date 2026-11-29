"""Ginobili training gates 0-5 plus the held-out tripwire: verdicts.

Every gate returns a dict with at least::

    {"gate": int, "pass": bool, "status": str,
     "metrics": {...}, "details": {...}}

Verdict taxonomy (Article II, "evidence before verdict"): the
``status`` field is the structured verdict; ``pass`` is kept as a
Boolean for automation compatibility.

- ``PASS``    -- pass true, integrity verified, criterion satisfied.
- ``FAIL``    -- pass false, integrity verified, criterion
  unsatisfied: a legitimate architectural failure, and useful
  evidence.
- ``INVALID`` -- pass false, integrity compromised, criterion
  inadmissible: the measurement itself cannot be trusted, so the
  result says nothing about the architecture. An INVALID result must
  never contribute to aggregate performance scores, architecture
  comparisons, or promotion decisions; its underlying measurements
  are retained in the record for forensic analysis (see
  :func:`summarize_verdicts`).

Integrity means the evidence a verdict rests on is complete, fresh,
and finite. For Gate 3 -- the gate whose verdict consumes routing
telemetry -- freshness is per bank and per batch: every expected
expert bank's ``last_routing`` must have been written by that
batch's own forward. The pre-taxonomy readback unioned observed k
across batches, which catches unexpected routing widths but can
conceal a bank whose telemetry is missing or stale for one batch
when other batches report valid values; a bank missing or stale for
any batch makes the verdict INVALID, as does any non-finite loss in
a gate whose verdict rests on loss measurements.

Gate summary:
- Gate 0 (identity): a freshly grafted model must reproduce the stock
  model's logits *exactly* (max abs diff == 0.0), because expert output
  projections are zero-initialised.
- Gate 1 (awakening): every expert's ``down_proj`` must have moved off
  zero (see :func:`ginobili.train.expert_weight_movement`).
- Gate 2 (specialization): an expert earns its identity only if ablating
  it raises the loss on its own tagged batches by more than ``threshold``.
  Ablation is done with removable forward hooks that zero the expert's
  output -- weights are never mutated.
- Gate 3 (collaboration): the full formation (``k_full``) must beat a
  single expert (``k_single``) on mean loss. Evaluation runs at fixed
  k: adaptive widening is forced off (threshold 0.0) for the duration
  of the gate, whatever the ambient config says, and the effective
  per-token k actually served is read back from the banks' routing and
  reported -- run 1's Gate 3 compared two differently-*widened* arms
  and its verdict was uninterpretable.
- Gate 4 (context endurance): losses must stay finite across sequence
  lengths and the longest-length loss must not grow by more than
  ``max_growth`` (relative) over the shortest-length loss.
- Gate 5 (generation smoke): greedy generation on fixed prompts must
  terminate -- EOS emitted within the token budget, not as the first
  token, and not as a repetition loop. Run 1's gates never generated a
  single token, so a model that could not produce a terminating
  sentence passed every gate; the incoherence surfaced only in a
  manual talk test after the full training run.
- Held-out tripwire (``heldout_tripwire``, unnumbered): the grafted
  model's pure lm_loss on held-out batches must not exceed the frozen
  base's (experts disabled) by more than the configured margin. This
  is the comparison run 1 never had: a graft trained on a broken
  objective sits *above* base loss, visibly, from the first checkpoint.

All gates run under ``no_grad`` in ``eval()`` mode (except Gate 1, which
is a pure weight readout) and restore the model's training mode, any
top-k override, and any config value they touched.
"""
from __future__ import annotations

import math

import torch

from .data import EXPERTS, EXPERT_INDEX
from .graft import GraftedMLP, iter_banks, set_top_k
from .train import expert_weight_movement


# ---------------------------------------------------------------- helpers

def _model_device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _move_batch(batch: dict, device) -> dict:
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()}


def _mean_loss(model, batches, device) -> float:
    """Mean of ``model(input_ids, labels).loss`` over collated batches."""
    losses = []
    with torch.no_grad():
        for batch in batches:
            b = _move_batch(batch, device)
            out = model(input_ids=b["input_ids"], labels=b["labels"])
            losses.append(float(out.loss.detach().cpu()))
    if not losses:
        return float("nan")
    return sum(losses) / len(losses)


def _as_input_ids(item, tokenizer, device) -> torch.Tensor:
    if isinstance(item, str):
        if tokenizer is None:
            raise TypeError(
                "gate0_identity: string prompts require a tokenizer")
        if hasattr(tokenizer, "encode"):
            ids = tokenizer.encode(item)
        else:
            ids = tokenizer(item)
        if isinstance(ids, dict):
            ids = ids["input_ids"]
        return torch.tensor(ids, dtype=torch.long, device=device).reshape(1, -1) \
            if not isinstance(ids, torch.Tensor) else ids.to(device)
    if isinstance(item, torch.Tensor):
        t = item.to(device=device, dtype=torch.long)
        return t.unsqueeze(0) if t.dim() == 1 else t
    # list[int] / tuple[int]
    return torch.tensor(list(item), dtype=torch.long, device=device).reshape(1, -1)


class _EvalMode:
    """Context manager: eval() + no_grad bookkeeping, restores train mode."""

    def __init__(self, *models):
        self._models = models
        self._was_training = []

    def __enter__(self):
        for m in self._models:
            self._was_training.append(m.training)
            m.eval()
        return self

    def __exit__(self, *exc):
        for m, was in zip(self._models, self._was_training):
            if was:
                m.train()
            else:
                m.eval()
        return False


class _FixedK:
    """Force ``widen_threshold = 0.0`` on every bank config; restore after.

    Gate evaluation must serve the fixed k the runtime serves (run-2
    spec lock). Banks built by one graft share a config object; each
    distinct config is saved once and restored on exit.
    """

    def __init__(self, model):
        self._saved = []
        seen = set()
        for _, bank in iter_banks(model):
            cfg = bank.config
            if id(cfg) not in seen:
                seen.add(id(cfg))
                self._saved.append((cfg, cfg.widen_threshold))

    def __enter__(self):
        for cfg, _ in self._saved:
            cfg.widen_threshold = 0.0
        return self

    def __exit__(self, *exc):
        for cfg, value in self._saved:
            cfg.widen_threshold = value
        return False


class _ExpertsDisabled:
    """Zero every expert's output via removable hooks (the frozen base).

    The grafted model with all expert branches zeroed is exactly the
    stock backbone (Gate 0's premise), computed on the same weights --
    no second model instance and no weight mutation.
    """

    def __init__(self, model):
        self._model = model
        self._handles = []

    def __enter__(self):
        for _, bank in iter_banks(self._model):
            for expert in bank.experts:
                self._handles.append(
                    expert.register_forward_hook(_zero_output_hook))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []
        return False


def _routing_ks_snapshot(model) -> set:
    """Per-token k values from the banks' most recent forward.

    Reads each grafted layer's ``last_routing["k"]`` -- the ground
    truth for whether a requested k was honoured or silently widened.
    """
    ks = set()
    core = model.model if hasattr(model, "model") else model
    for layer in getattr(core, "layers", []):
        routing = getattr(getattr(layer, "mlp", None), "last_routing", None)
        if routing is not None:
            ks.update(int(v) for v in routing["k"].flatten().tolist())
    return ks


# ------------------------------------------------------- verdict taxonomy

STATUS_PASS = "PASS"
STATUS_FAIL = "FAIL"
STATUS_INVALID = "INVALID"


def _verdict(gate, passed, metrics, details, integrity_problems=()):
    """Assemble a gate result under the Article II verdict taxonomy.

    ``integrity_problems`` lists every way the evidence behind this
    verdict is compromised (missing or stale routing telemetry,
    non-finite measurements, absent evidence). Any problem makes the
    verdict INVALID and forces ``pass`` false: an integrity violation
    invalidates the result regardless of performance. With sound
    evidence the verdict is PASS when the criterion held and FAIL
    when it did not. The problems are recorded under
    ``details["integrity"]`` so the record is self-describing.
    """
    problems = list(integrity_problems)
    if problems:
        status = STATUS_INVALID
        passed = False
    elif passed:
        status = STATUS_PASS
    else:
        status = STATUS_FAIL
    details = dict(details)
    details["integrity"] = {"verified": not problems, "problems": problems}
    return {"gate": gate, "pass": bool(passed), "status": status,
            "metrics": metrics, "details": details}


def _grafted_mlps(model):
    """(layer_index, GraftedMLP) for every grafted layer, in order."""
    core = model.model if hasattr(model, "model") else model
    found = []
    for i, layer in enumerate(getattr(core, "layers", [])):
        mlp = getattr(layer, "mlp", None)
        if isinstance(mlp, GraftedMLP):
            found.append((i, mlp))
    return found


def _mean_loss_and_routing_evidence(model, batches, device):
    """Mean loss over ``batches`` + per-batch FRESH routing evidence.

    For every batch, each grafted layer's ``last_routing`` object is
    snapshotted before the forward and re-read after it. A bank's
    evidence for a batch is fresh only if that batch's own forward
    replaced the routing object; telemetry left over from an earlier
    forward is stale, and a bank that produced no routing at all is
    missing. Unioning k values across batches (the pre-taxonomy
    readback) cannot see either case when other batches report valid
    values -- this collector can, and records exactly which banks
    failed which batch.

    Returns ``(mean_loss, report)``; the report carries
    ``expected_banks``, one ``per_batch`` entry per batch (its loss,
    the fresh per-bank k values, and the missing/stale bank indices),
    ``evidence_complete`` (every expected bank fresh for every batch,
    and at least one bank exists), ``losses_finite``, and ``ks_union``
    (sorted union of the fresh per-bank k values).
    """
    mlps = _grafted_mlps(model)
    losses = []
    per_batch = []
    ks_union = set()
    with torch.no_grad():
        for batch in batches:
            before = {i: mlp.last_routing for i, mlp in mlps}
            b = _move_batch(batch, device)
            out = model(input_ids=b["input_ids"], labels=b["labels"])
            loss = float(out.loss.detach().cpu())
            losses.append(loss)
            bank_ks, missing, stale = {}, [], []
            for i, mlp in mlps:
                routing = mlp.last_routing
                if routing is None:
                    missing.append(i)
                elif routing is before[i]:
                    stale.append(i)
                else:
                    ks = sorted({int(v)
                                 for v in routing["k"].flatten().tolist()})
                    bank_ks[i] = ks
                    ks_union.update(ks)
            per_batch.append({"loss": loss, "bank_ks": bank_ks,
                              "missing_banks": missing,
                              "stale_banks": stale})
    mean = (sum(losses) / len(losses)) if losses else float("nan")
    report = {
        "expected_banks": [i for i, _ in mlps],
        "per_batch": per_batch,
        "evidence_complete": bool(mlps) and all(
            not e["missing_banks"] and not e["stale_banks"]
            for e in per_batch),
        "losses_finite": bool(losses)
        and all(math.isfinite(v) for v in losses),
        "ks_union": sorted(ks_union),
    }
    return mean, report


def summarize_verdicts(results):
    """Aggregate gate results under the Article II verdict taxonomy.

    INVALID results are excluded from every aggregate score: they
    count neither as passes nor as failures in ``pass_rate``, because
    an integrity-compromised measurement is not evidence about the
    architecture. Their full records -- metrics included -- are
    retained under ``invalid`` for forensic analysis. ``overall_pass``
    is true only when every result is PASS: a FAIL is a legitimate
    negative verdict and an INVALID leaves the evaluation
    inadmissible, so neither supports promotion.

    Accepts gate result dicts as returned by the gate functions (a
    result without a ``status`` field falls back to its Boolean
    ``pass``). The inputs are not mutated.
    """
    results = list(results)
    counts = {STATUS_PASS: 0, STATUS_FAIL: 0, STATUS_INVALID: 0}
    verdicts = []
    invalid = []
    for r in results:
        status = r.get("status") or (
            STATUS_PASS if r.get("pass") else STATUS_FAIL)
        counts[status] = counts.get(status, 0) + 1
        verdicts.append({"gate": r.get("gate"), "status": status,
                         "pass": bool(r.get("pass"))})
        if status == STATUS_INVALID:
            invalid.append(r)
    admissible = counts[STATUS_PASS] + counts[STATUS_FAIL]
    return {
        "counts": counts,
        "admissible": admissible,
        "passed": counts[STATUS_PASS],
        "pass_rate": (counts[STATUS_PASS] / admissible)
        if admissible else None,
        "overall_pass": bool(results)
        and counts[STATUS_PASS] == len(results),
        "verdicts": verdicts,
        "invalid": invalid,
    }


# ------------------------------------------------------------------ gates

def gate0_identity(model_stock, model_grafted, prompts=None, tokenizer=None,
                   input_ids_list=None, **kwargs):
    """Gate 0: grafted logits must equal stock logits exactly.

    ``prompts`` (also accepted as ``input_ids_list`` or the ``input_ids``
    kwarg) is a list whose items are input_ids tensors, lists of ints, or
    -- with ``tokenizer`` supplied -- strings.
    """
    if prompts is None:
        prompts = input_ids_list if input_ids_list is not None \
            else kwargs.get("input_ids")
    if prompts is None:
        raise TypeError("gate0_identity requires a list of prompts/input_ids")
    prompts = list(prompts)

    stock_device = _model_device(model_stock)
    grafted_device = _model_device(model_grafted)

    max_abs_diff = 0.0
    per_prompt = []
    with _EvalMode(model_stock, model_grafted), torch.no_grad():
        for item in prompts:
            ids_stock = _as_input_ids(item, tokenizer, stock_device)
            ids_grafted = _as_input_ids(item, tokenizer, grafted_device)
            logits_stock = model_stock(ids_stock).logits
            logits_grafted = model_grafted(ids_grafted).logits
            if logits_stock.shape != logits_grafted.shape:
                diff = float("inf")
            else:
                diff = float((logits_stock.detach().cpu()
                              - logits_grafted.detach().cpu())
                             .abs().max().item()) if logits_stock.numel() else 0.0
            per_prompt.append(diff)
            max_abs_diff = max(max_abs_diff, diff)

    passed = max_abs_diff == 0.0
    problems = []
    if not math.isfinite(max_abs_diff):
        problems.append(
            f"max_abs_diff is not finite ({max_abs_diff}): the logit "
            "comparison measurement is compromised")
    return _verdict(
        0, passed,
        {
            "max_abs_diff": max_abs_diff,
            "num_prompts": len(prompts),
        },
        {
            "per_prompt_max_abs_diff": per_prompt,
            "criterion": "max_abs_diff == 0.0 exactly",
        },
        problems)


def gate1_awakening(model, threshold: float = 0.0):
    """Gate 1: every expert's down_proj total |weight| must exceed threshold."""
    movement = expert_weight_movement(model)
    per_expert_pass = {name: (value > threshold)
                       for name, value in movement.items()}
    passed = all(per_expert_pass.values()) if per_expert_pass else False
    values = list(movement.values())
    problems = []
    if not movement:
        problems.append("no experts found: no awakening evidence")
    elif not all(math.isfinite(v) for v in values):
        problems.append("non-finite expert movement measurement")
    return _verdict(
        1, passed,
        {
            "threshold": threshold,
            "min_movement": min(values) if values else 0.0,
            "mean_movement": (sum(values) / len(values)) if values else 0.0,
            "num_awake": sum(1 for v in per_expert_pass.values() if v),
            "num_experts": len(movement),
        },
        {
            "movement": movement,
            "per_expert_pass": per_expert_pass,
        },
        problems)


def _zero_output_hook(module, inputs, output):
    return torch.zeros_like(output)


def gate2_ablation(model, eval_batches_by_expert=None, base_loss_by_expert=None,
                   threshold: float = 0.0):
    """Gate 2: per-expert ablation proof of specialization.

    For each expert ``e``: ``delta = loss_without_e - loss_with_e`` on
    ``e``'s tagged batches; ``e`` earns its identity iff ``delta >
    threshold``. Ablation zeroes ``e``'s output in every bank via a
    removable forward hook on its ``MicroExpert`` module -- no weights
    are mutated and hooks are always removed afterwards.

    ``base_loss_by_expert`` may supply precomputed ``loss_with_e`` values;
    experts missing from it get theirs computed live.
    """
    eval_batches_by_expert = eval_batches_by_expert or {}
    base_loss_by_expert = base_loss_by_expert or {}
    device = _model_device(model)
    banks = list(iter_banks(model))

    per_expert = {}
    problems = []
    with _EvalMode(model):
        for name in EXPERTS:
            batches = eval_batches_by_expert.get(name)
            if not batches:
                per_expert[name] = {
                    "earned": False,
                    "reason": "no eval data",
                    "loss_with": None,
                    "loss_without": None,
                    "delta": None,
                }
                problems.append(f"expert {name}: no eval data")
                continue
            if name in base_loss_by_expert:
                loss_with = float(base_loss_by_expert[name])
            else:
                loss_with = _mean_loss(model, batches, device)

            idx = EXPERT_INDEX[name]
            handles = []
            try:
                for _layer_idx, bank in banks:
                    if idx < len(bank.experts):
                        handles.append(
                            bank.experts[idx].register_forward_hook(_zero_output_hook))
                loss_without = _mean_loss(model, batches, device)
            finally:
                for h in handles:
                    h.remove()

            delta = loss_without - loss_with
            if not all(math.isfinite(v)
                       for v in (loss_with, loss_without, delta)):
                problems.append(
                    f"expert {name}: non-finite loss measurement")
            per_expert[name] = {
                "earned": bool(delta > threshold),
                "loss_with": loss_with,
                "loss_without": loss_without,
                "delta": delta,
                "num_batches": len(batches),
            }

    deltas = [v["delta"] for v in per_expert.values() if v["delta"] is not None]
    passed = all(v["earned"] for v in per_expert.values())
    return _verdict(
        2, passed,
        {
            "threshold": threshold,
            "num_earned": sum(1 for v in per_expert.values() if v["earned"]),
            "num_experts": len(EXPERTS),
            "mean_delta": (sum(deltas) / len(deltas)) if deltas else None,
        },
        {"per_expert": per_expert},
        problems)


def gate3_collaboration(model, batches, k_full: int = 6, k_single: int = 1):
    """Gate 3: mean loss at ``k_full`` must be below mean loss at ``k_single``.

    Both arms are evaluated at fixed k: adaptive widening is forced off
    (``widen_threshold`` pinned to 0.0 on every bank config, restored
    afterwards) regardless of the ambient config, and the effective
    per-token k served by each arm is read back from the banks' routing
    across EVERY evaluated batch and reported as ``effective_k_full`` /
    ``effective_k_single``. The verdict fails closed: it passes only if
    the readback verifies both arms served exactly the requested k for
    every batch (``fixed_k_verified``) AND the loss condition holds --
    a routing regression that widened k mid-gate could otherwise
    improve the full arm's loss and produce a misleading green gate.
    With widening live, run 1's "k=1" arm actually served per-token k
    up to full court on most tokens, so the comparison measured nothing.

    Under the Article II taxonomy the readback must also be FRESH:
    every expected expert bank must produce routing evidence written
    by each batch's own forward (see
    :func:`_mean_loss_and_routing_evidence`). A bank whose telemetry
    is missing or stale for any batch, an arm that served a k other
    than the requested one, or a non-finite loss makes the verdict
    INVALID -- the evaluation did not verifiably run the configuration
    it claims, whatever the losses say.
    """
    batches = list(batches) if batches else []
    device = _model_device(model)
    if not batches:
        return _verdict(
            3, False,
            {"k_full": k_full, "k_single": k_single,
             "loss_k_full": None, "loss_k_single": None,
             "num_batches": 0},
            {"reason": "no eval batches"},
            ["no eval batches: no evidence to evaluate"])
    with _EvalMode(model), _FixedK(model):
        try:
            set_top_k(model, k_full)
            loss_full, ev_full = _mean_loss_and_routing_evidence(
                model, batches, device)
            set_top_k(model, k_single)
            loss_single, ev_single = _mean_loss_and_routing_evidence(
                model, batches, device)
        finally:
            set_top_k(model, None)
    problems = []
    for arm, ev, want in (("full", ev_full, k_full),
                          ("single", ev_single, k_single)):
        if not ev["evidence_complete"]:
            problems.append(
                f"{arm} arm: routing evidence missing or stale for at "
                "least one expected bank in at least one batch (see "
                "details.routing_evidence)")
        elif ev["ks_union"] != [want]:
            problems.append(
                f"{arm} arm: served k {ev['ks_union']} != requested "
                f"[{want}]")
        if not ev["losses_finite"]:
            problems.append(f"{arm} arm: non-finite loss measurement")
    fixed_k_verified = bool(
        ev_full["evidence_complete"] and ev_single["evidence_complete"]
        and ev_full["ks_union"] == [k_full]
        and ev_single["ks_union"] == [k_single])
    passed = bool(fixed_k_verified and loss_full < loss_single)
    return _verdict(
        3, passed,
        {
            "k_full": k_full,
            "k_single": k_single,
            "loss_k_full": loss_full,
            "loss_k_single": loss_single,
            "improvement": loss_single - loss_full,
            "num_batches": len(batches),
            "effective_k_full": ev_full["ks_union"],
            "effective_k_single": ev_single["ks_union"],
        },
        {
            "criterion": "fixed_k_verified and loss_k_full < loss_k_single",
            "widen_threshold_forced": 0.0,
            "fixed_k_verified": fixed_k_verified,
            "routing_evidence": {"full": ev_full, "single": ev_single},
        },
        problems)


def gate4_context(model, make_batch, lengths=(16, 64, 256),
                  max_growth: float = 2.0):
    """Gate 4: context endurance across sequence lengths.

    ``make_batch(length)`` must return one collated batch of that sequence
    length. Pass iff every loss is finite and
    ``loss(longest) <= loss(shortest) * (1 + max_growth)``.
    Default ``max_growth=2.0``: the longest-context loss may at most
    triple the shortest-context loss.
    """
    lengths = list(lengths)
    device = _model_device(model)
    losses = {}
    with _EvalMode(model), torch.no_grad():
        for length in lengths:
            batch = _move_batch(make_batch(length), device)
            out = model(input_ids=batch["input_ids"], labels=batch["labels"])
            losses[int(length)] = float(out.loss.detach().cpu())

    all_finite = all(math.isfinite(v) for v in losses.values())
    shortest = losses[int(lengths[0])]
    longest = losses[int(lengths[-1])]
    growth = None
    within = False
    if all_finite:
        if shortest > 0:
            growth = (longest - shortest) / shortest
            within = bool(longest <= shortest * (1.0 + max_growth))
        elif shortest == 0:
            growth = 0.0 if longest == 0 else float("inf")
            within = bool(longest == 0)
        else:  # negative loss is not expected for CE; treat bound literally
            within = bool(longest <= shortest * (1.0 + max_growth))
    passed = bool(all_finite and within)
    problems = []
    if not all_finite:
        bad = [int(k) for k, v in losses.items() if not math.isfinite(v)]
        problems.append(f"non-finite loss at length(s) {bad}")
    return _verdict(
        4, passed,
        {
            "losses_by_length": {str(k): v for k, v in losses.items()},
            "all_finite": all_finite,
            "max_growth": max_growth,
            "growth": growth,
            "loss_shortest": shortest,
            "loss_longest": longest,
        },
        {
            "lengths": [int(x) for x in lengths],
            "criterion": "all losses finite and "
                         "loss(longest) <= loss(shortest) * (1 + max_growth)",
        },
        problems)


# ------------------------------------------------- held-out tripwire

def _tripwire_margin(model, margin):
    if margin is not None:
        return float(margin)
    for _, bank in iter_banks(model):
        return float(getattr(bank.config, "heldout_tripwire_margin", 0.5))
    return 0.5


def heldout_tripwire(model, batches, margin: float = None):
    """Tripwire: grafted lm_loss vs frozen-base lm_loss on held-out data.

    Computes the *pure* LM loss (``model(input_ids, labels).loss`` --
    never the combined training objective of LM + routing supervision +
    load balance) for the grafted model and for the frozen base (the
    same model with every expert branch zeroed by hooks) on identical
    batches. Fails iff ``grafted - base > margin``. ``margin`` defaults
    to ``GinobiliConfig.heldout_tripwire_margin`` read from the model's
    bank config. Runnable at any checkpoint: run 1's graft would have
    tripped this by roughly +3.5 from the first checkpoint onward.
    """
    batches = list(batches) if batches else []
    device = _model_device(model)
    margin = _tripwire_margin(model, margin)
    if not batches:
        return _verdict(
            "tripwire", False,
            {"grafted_lm_loss": None, "base_lm_loss": None,
             "delta": None, "margin": margin, "num_batches": 0},
            {"reason": "no eval batches"},
            ["no eval batches: no evidence to evaluate"])
    with _EvalMode(model):
        grafted = _mean_loss(model, batches, device)
        with _ExpertsDisabled(model):
            base = _mean_loss(model, batches, device)
    delta = grafted - base
    passed = bool(math.isfinite(delta) and delta <= margin)
    problems = []
    if not all(math.isfinite(v) for v in (grafted, base, delta)):
        problems.append(
            f"non-finite loss measurement (grafted={grafted}, "
            f"base={base})")
    return _verdict(
        "tripwire", passed,
        {
            "grafted_lm_loss": grafted,
            "base_lm_loss": base,
            "delta": delta,
            "margin": margin,
            "num_batches": len(batches),
        },
        {
            "criterion": "grafted_lm_loss - base_lm_loss <= margin "
                         "on identical held-out batches (pure LM loss)",
        },
        problems)


# ------------------------------------------------------- generation

def _max_ngram_repeats(tokens, n: int) -> int:
    """Highest occurrence count of any n-gram in ``tokens`` (0 if too short)."""
    if n <= 0 or len(tokens) < n:
        return 0
    counts = {}
    best = 0
    for i in range(len(tokens) - n + 1):
        gram = tuple(tokens[i:i + n])
        counts[gram] = counts.get(gram, 0) + 1
        best = max(best, counts[gram])
    return best


def gate5_generation(model, prompts, eos_id: int, tokenizer=None,
                     max_new_tokens: int = 64, ngram: int = 4,
                     max_ngram_repeats: int = 3):
    """Gate 5: generation smoke -- the model must produce terminating text.

    Greedy-decodes each prompt (same item types as Gate 0: input-id
    tensors, lists of ints, or strings with ``tokenizer``) up to
    ``max_new_tokens``. A prompt passes iff generation

    - emits ``eos_id`` within the budget (a model never trained to stop
      fails here -- run 1 would have, on every prompt),
    - does not emit ``eos_id`` as the very first token (degenerate
      instant-stop), and
    - is not a repetition loop: no ``ngram``-gram may occur more than
      ``max_ngram_repeats`` times in the generated tokens.

    The gate passes iff every prompt passes. Cheap by design: it is
    meant to run against every checkpoint, not just the final one.
    """
    prompts = list(prompts) if prompts else []
    device = _model_device(model)
    per_prompt = []
    with _EvalMode(model), torch.no_grad():
        for item in prompts:
            ids = _as_input_ids(item, tokenizer, device)
            generated = []
            current = ids
            for _ in range(max_new_tokens):
                logits = model(current).logits
                nxt = int(torch.argmax(logits[:, -1, :], dim=-1).item())
                generated.append(nxt)
                if nxt == eos_id:
                    break
                nxt_t = torch.tensor([[nxt]], dtype=torch.long, device=device)
                current = torch.cat([current, nxt_t], dim=1)
            emitted_eos = bool(generated) and generated[-1] == eos_id
            immediate_eos = bool(generated) and generated[0] == eos_id
            body = generated[:-1] if emitted_eos else list(generated)
            repeats = _max_ngram_repeats(body, ngram)
            degenerate = repeats > max_ngram_repeats
            per_prompt.append({
                "tokens": generated,
                "length": len(generated),
                "emitted_eos": emitted_eos,
                "immediate_eos": immediate_eos,
                "max_ngram_repeats": repeats,
                "degenerate_loop": degenerate,
                "pass": bool(emitted_eos and not immediate_eos
                             and not degenerate),
            })
    passed = bool(per_prompt) and all(p["pass"] for p in per_prompt)
    problems = []
    if not per_prompt:
        problems.append("no prompts: no generation evidence")
    return _verdict(
        5, passed,
        {
            "num_prompts": len(per_prompt),
            "num_passed": sum(1 for p in per_prompt if p["pass"]),
            "eos_fraction": (sum(1 for p in per_prompt if p["emitted_eos"])
                             / len(per_prompt)) if per_prompt else 0.0,
            "eos_id": eos_id,
            "max_new_tokens": max_new_tokens,
        },
        {
            "per_prompt": per_prompt,
            "criterion": "every prompt emits EOS within budget, not as "
                         "the first token, with no n-gram repeated more "
                         "than max_ngram_repeats times",
            "ngram": ngram,
            "max_ngram_repeats": max_ngram_repeats,
        },
        problems)
