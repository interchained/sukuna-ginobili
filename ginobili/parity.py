"""Gate 0 numerical parity harness: three-way teacher-forced comparison.

Gate 0 is permanent infrastructure for the Sukuna family ("Train what we
serve. Serve what we train."). The pre-existing ``gate0_identity`` check
proves a freshly grafted model is bit-identical to its stock backbone.
This harness EXTENDS Gate 0 along the serving path: it compares the same
tokenized inputs, teacher-forced, across three implementations of the
same model --

- **A** = the PyTorch checkpoint (fixed k, eval mode), produced here;
- **B** = the unquantized GGUF running in llama.cpp;
- **C** = the quantized GGUF in the production configuration.

A->B isolates *implementation correctness* (export + runtime graph).
B->C isolates the *quantization effect*. Tolerances are empirical per
precision; bitwise equality is NOT required anywhere except the
original identity check, which this module does not touch.

The tool is manual by design (Mark, 2026-11-29: "I don't think we need
to automate it"): ``scripts/parity_check.py`` runs it against any
checkpoint, pack, or runtime revision without a training run.

Dump format (the contract every side produces)
-----------------------------------------------
A dump is a single ``.npz`` file with these arrays:

- ``meta_json``: 0-d unicode array, JSON object with keys:
  ``format`` (``"ginobili-parity-dump"``), ``version`` (1), ``side``
  (``"A"``/``"B"``/``"C"``), ``label``, ``source`` (free text: checkpoint
  path, GGUF name, runtime revision...), ``k`` (fixed routing width, or
  null), ``eot_id`` (token whose probability is tracked; 128009 for
  Llama-3.1), ``seq_len``, ``vocab_size``, ``num_layers``.
- ``input_ids``: int64 ``[T]`` -- the ONE token sequence every side was
  teacher-forced on. Comparisons are only valid between dumps whose
  ``input_ids`` are identical; anything else is INVALID, not FAIL.
- ``logits``: float32 ``[T, V]`` -- per-position logits.
- ``eot_prob`` (optional): float32 ``[T]`` -- softmax probability of
  ``eot_id`` at each position.
- ``residual_norms`` (optional): float32 ``[L, T]`` -- L2 norm of the
  residual stream after each decoder layer, per position. Used to
  locate the FIRST layer where two sides diverge.
- ``expert_ids`` (optional): int32 ``[L, T, K]`` -- selected expert ids
  per layer/position, padded with -1 beyond the per-position k.
- ``expert_probs`` (optional): float32 ``[L, T, K]`` -- the raw softmax
  probability aligned with ``expert_ids`` (0.0 in padded slots). The
  selected softmax mass at a position is the sum over its valid slots.

A llama.cpp-side producer emits B/C dumps by running the GGUF
teacher-forced on ``input_ids`` and writing the same arrays (logits at
minimum; routing/residual arrays when the runtime build exposes them).
Evidence a side does not carry is reported as missing in the comparison
report -- never silently skipped (Article II).
"""
from __future__ import annotations

import json
import math

import numpy as np
import torch

from .graft import iter_banks, set_top_k

DUMP_FORMAT = "ginobili-parity-dump"
DUMP_VERSION = 1
EOT_ID_LLAMA31 = 128009

# Empirical starting tolerances per precision. These are NOT derived
# from theory; they are the values a healthy export is expected to sit
# comfortably inside, to be tightened/loosened from measured runs.
# ``require_routing`` / ``require_residual_norms``: when True, a dump
# missing that evidence class makes the pair INVALID instead of merely
# noting the absence.
TOLERANCE_PRESETS: dict[str, dict] = {
    "strict": {  # same-precision re-implementation (e.g. A vs B, fp32)
        "logit_max_abs": 1e-3,
        "logit_rmse": 1e-4,
        "logit_cosine_min": 0.999999,
        "kl_max": 1e-5,
        "top1_agreement_min": 1.0,
        "top5_agreement_min": 1.0,
        "eot_prob_max_abs": 1e-4,
        "residual_norm_max_abs": 1e-3,
        "expert_agreement_min": 1.0,
        "expert_mass_max_abs": 1e-4,
        "require_routing": False,
        "require_residual_norms": False,
    },
    "bf16": {
        "logit_max_abs": 0.25,
        "logit_rmse": 0.02,
        "logit_cosine_min": 0.999,
        "kl_max": 0.01,
        "top1_agreement_min": 0.99,
        "top5_agreement_min": 0.999,
        "eot_prob_max_abs": 0.01,
        "residual_norm_max_abs": 0.05,
        "expert_agreement_min": 0.99,
        "expert_mass_max_abs": 0.01,
        "require_routing": False,
        "require_residual_norms": False,
    },
    "q8_0": {
        "logit_max_abs": 0.5,
        "logit_rmse": 0.05,
        "logit_cosine_min": 0.995,
        "kl_max": 0.05,
        "top1_agreement_min": 0.97,
        "top5_agreement_min": 0.99,
        "eot_prob_max_abs": 0.02,
        "residual_norm_max_abs": 0.1,
        "expert_agreement_min": 0.97,
        "expert_mass_max_abs": 0.02,
        "require_routing": False,
        "require_residual_norms": False,
    },
    "q4_k_m": {
        "logit_max_abs": 1.5,
        "logit_rmse": 0.2,
        "logit_cosine_min": 0.98,
        "kl_max": 0.25,
        "top1_agreement_min": 0.90,
        "top5_agreement_min": 0.97,
        "eot_prob_max_abs": 0.05,
        "residual_norm_max_abs": 0.5,
        "expert_agreement_min": 0.90,
        "expert_mass_max_abs": 0.05,
        "require_routing": False,
        "require_residual_norms": False,
    },
}

_MISMATCH_CAP = 100  # cap on individually listed expert-mismatch positions


# ---------------------------------------------------------------------------
# Dump construction / IO
# ---------------------------------------------------------------------------

def make_dump(input_ids, logits, *, eot_prob=None, residual_norms=None,
              expert_ids=None, expert_probs=None, side="", label="",
              source="", k=None, eot_id=EOT_ID_LLAMA31) -> dict:
    """Build (and shape-validate) a parity dump as a plain dict.

    ``input_ids``: ``[T]`` ints. ``logits``: ``[T, V]`` floats. Optional
    evidence arrays follow the schema in the module docstring. Returns
    ``{"meta": {...}, "input_ids": ..., "logits": ..., ...}`` with numpy
    arrays, ready for :func:`save_dump` or :func:`compare_dumps`.
    """
    ids = np.asarray(input_ids, dtype=np.int64).reshape(-1)
    lg = np.asarray(logits, dtype=np.float32)
    if lg.ndim != 2 or lg.shape[0] != ids.shape[0]:
        raise ValueError(
            f"logits must be [T, V] with T == len(input_ids) "
            f"({ids.shape[0]}); got shape {lg.shape}")
    dump: dict = {"input_ids": ids, "logits": lg}
    t = ids.shape[0]
    if eot_prob is not None:
        ep = np.asarray(eot_prob, dtype=np.float32).reshape(-1)
        if ep.shape[0] != t:
            raise ValueError(f"eot_prob must be [T]={t}; got {ep.shape}")
        dump["eot_prob"] = ep
    if residual_norms is not None:
        rn = np.asarray(residual_norms, dtype=np.float32)
        if rn.ndim != 2 or rn.shape[1] != t:
            raise ValueError(f"residual_norms must be [L, T={t}]; got {rn.shape}")
        dump["residual_norms"] = rn
    if (expert_ids is None) != (expert_probs is None):
        raise ValueError("expert_ids and expert_probs must be given together")
    if expert_ids is not None:
        ei = np.asarray(expert_ids, dtype=np.int32)
        epr = np.asarray(expert_probs, dtype=np.float32)
        if ei.shape != epr.shape or ei.ndim != 3 or ei.shape[1] != t:
            raise ValueError(
                f"expert_ids/expert_probs must share shape [L, T={t}, K]; "
                f"got {ei.shape} / {epr.shape}")
        dump["expert_ids"] = ei
        dump["expert_probs"] = epr
    num_layers = 0
    if "residual_norms" in dump:
        num_layers = int(dump["residual_norms"].shape[0])
    elif "expert_ids" in dump:
        num_layers = int(dump["expert_ids"].shape[0])
    dump["meta"] = {
        "format": DUMP_FORMAT,
        "version": DUMP_VERSION,
        "side": side,
        "label": label,
        "source": source,
        "k": k,
        "eot_id": int(eot_id),
        "seq_len": int(t),
        "vocab_size": int(lg.shape[1]),
        "num_layers": num_layers,
    }
    return dump


def save_dump(dump: dict, path) -> None:
    """Write a dump dict (from :func:`make_dump`/:func:`dump_from_model`)
    to ``path`` as ``.npz``."""
    arrays = {key: val for key, val in dump.items() if key != "meta"}
    arrays["meta_json"] = np.array(json.dumps(dump["meta"]))
    np.savez(path, **arrays)


def load_dump(path) -> dict:
    """Load a ``.npz`` parity dump back into the dict shape
    :func:`make_dump` returns."""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(z["meta_json"].item())
        if meta.get("format") != DUMP_FORMAT:
            raise ValueError(f"{path}: not a {DUMP_FORMAT} file")
        dump = {"meta": meta}
        for key in ("input_ids", "logits", "eot_prob", "residual_norms",
                    "expert_ids", "expert_probs"):
            if key in z.files:
                dump[key] = z[key]
    return dump


# ---------------------------------------------------------------------------
# A side: PyTorch producer
# ---------------------------------------------------------------------------

def apply_checkpoint(model, path):
    """Load a training checkpoint's weights into a grafted model.

    Accepts a raw ``state_dict`` or a dict carrying one under
    ``"state_dict"`` / ``"model"``. Strict load: a checkpoint that does
    not match the model exactly is an error, not a partial graft.
    """
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    elif isinstance(state, dict) and "model" in state \
            and isinstance(state["model"], dict):
        state = state["model"]
    model.load_state_dict(state, strict=True)
    return model


def dump_from_model(model, input_ids, *, k: int | None = None,
                    eot_id: int = EOT_ID_LLAMA31, side: str = "A",
                    label: str = "", source: str = "") -> dict:
    """Run one teacher-forced forward and capture a parity dump (side A).

    Fixed k is part of the contract: the harness pins every bank to
    ``k`` (the config's ``top_k`` when ``k`` is None) via
    ``force_top_k`` for the duration of the forward, and refuses to run
    if any bank's config has adaptive widening enabled
    (``widen_threshold != 0``) -- a widened forward is not a fixed-k
    forward and its routing evidence would not be comparable to the
    runtime's fixed-k graph.
    """
    banks = [bank for _, bank in iter_banks(model)]
    if not banks:
        raise ValueError("dump_from_model: model has no grafted expert banks")
    for bank in banks:
        if bank.config.widen_threshold != 0:
            raise ValueError(
                "dump_from_model: widen_threshold != 0 on a bank; parity "
                "requires the locked fixed-k configuration")
    if k is None:
        k = banks[0].config.top_k

    ids = torch.as_tensor(input_ids, dtype=torch.long)
    if ids.dim() == 2:
        if ids.shape[0] != 1:
            raise ValueError("parity dumps are single-sequence: batch must be 1")
        ids = ids[0]
    ids = ids.reshape(1, -1)

    core = model.model if hasattr(model, "model") else model
    layers = list(core.layers)
    residual: list[torch.Tensor] = []

    def _hook(_mod, _inp, out):
        hidden = out[0] if isinstance(out, tuple) else out
        residual.append(hidden.detach().float().norm(dim=-1)[0].cpu())

    handles = [layer.register_forward_hook(_hook) for layer in layers]
    was_training = model.training
    model.eval()
    set_top_k(model, k)
    try:
        with torch.no_grad():
            logits = model(ids, use_cache=False).logits[0].float().cpu()
    finally:
        set_top_k(model, None)
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    t = ids.shape[1]
    vocab = logits.shape[-1]
    kwargs: dict = {}
    if eot_id < vocab:
        probs = torch.softmax(logits.double(), dim=-1)
        kwargs["eot_prob"] = probs[:, eot_id].numpy().astype(np.float32)
    if len(residual) == len(layers):
        kwargs["residual_norms"] = torch.stack(residual).numpy().astype(np.float32)

    # Routing evidence: each GraftedMLP stashes its last routing dict.
    expert_ids, expert_probs = [], []
    routing_ok = True
    for layer in layers:
        mlp = layer.mlp
        routing = getattr(mlp, "last_routing", None)
        if routing is None:
            routing_ok = False
            break
        idx = routing["indices"][0].cpu()          # [T, Kmax]
        vals = routing["values"][0].cpu()          # [T, Kmax]
        ks = routing["k"][0].cpu()                 # [T]
        slots = torch.arange(idx.shape[1]).unsqueeze(0)
        valid = slots < ks.unsqueeze(1)
        expert_ids.append(torch.where(valid, idx, torch.full_like(idx, -1)))
        expert_probs.append(torch.where(valid, vals, torch.zeros_like(vals)))
    if routing_ok and expert_ids:
        kwargs["expert_ids"] = torch.stack(expert_ids).numpy().astype(np.int32)
        kwargs["expert_probs"] = torch.stack(expert_probs).numpy().astype(np.float32)

    return make_dump(ids[0].cpu().numpy(), logits.numpy(), side=side,
                     label=label, source=source, k=int(k), eot_id=eot_id,
                     **kwargs)


# ---------------------------------------------------------------------------
# Comparison engine (pure: dumps in, report out)
# ---------------------------------------------------------------------------

def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def _check(report: dict, name: str, value: float, limit: float,
           mode: str) -> bool:
    """Record one tolerance check; mode 'max' = value must be <= limit,
    'min' = value must be >= limit. Returns True when within tolerance."""
    ok = value <= limit if mode == "max" else value >= limit
    report["checks"][name] = {"value": float(value), "limit": float(limit),
                              "pass": bool(ok)}
    return ok


def compare_dumps(ref: dict, other: dict, tolerances: dict | None = None,
                  pair: str = "") -> dict:
    """Compare two dumps at identical token positions.

    Verdicts follow the Article II taxonomy: PASS (integrity verified,
    all metrics within tolerance), FAIL (integrity verified, a metric
    breached tolerance -- a real numerical divergence), INVALID (the
    comparison itself is not evidence: different inputs, missing
    logits, or evidence the tolerance table requires is absent).
    """
    tol = dict(TOLERANCE_PRESETS["strict"])
    if tolerances:
        tol.update(tolerances)
    report: dict = {
        "pair": pair or f"{ref['meta'].get('side', '?')}->"
                        f"{other['meta'].get('side', '?')}",
        "ref": ref["meta"].get("label") or ref["meta"].get("source", ""),
        "other": other["meta"].get("label") or other["meta"].get("source", ""),
        "verdict": "PASS",
        "metrics": {},
        "checks": {},
        "missing_evidence": [],
        "invalid_reasons": [],
        "first_divergence_layer": None,
    }

    # --- integrity: same inputs, same shapes, logits present ----------
    if "logits" not in ref or "logits" not in other:
        report["invalid_reasons"].append("a dump is missing logits")
    if not np.array_equal(ref["input_ids"], other["input_ids"]):
        report["invalid_reasons"].append(
            "input_ids differ: the two sides were not teacher-forced on "
            "identical inputs")
    elif "logits" in ref and "logits" in other \
            and ref["logits"].shape != other["logits"].shape:
        report["invalid_reasons"].append(
            f"logits shapes differ: {ref['logits'].shape} vs "
            f"{other['logits'].shape}")
    if report["invalid_reasons"]:
        report["verdict"] = "INVALID"
        return report

    a = ref["logits"].astype(np.float64)
    b = other["logits"].astype(np.float64)
    diff = a - b
    m = report["metrics"]
    m["logit_max_abs"] = float(np.abs(diff).max())
    m["logit_rmse"] = float(np.sqrt(np.mean(diff * diff)))
    denom = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    cos = np.where(denom > 0,
                   np.sum(a * b, axis=-1) / np.maximum(denom, 1e-30), 1.0)
    m["logit_cosine_mean"] = float(cos.mean())
    m["logit_cosine_min"] = float(cos.min())
    pa, pb = _softmax(a), _softmax(b)
    kl = np.sum(pa * (np.log(np.maximum(pa, 1e-30))
                      - np.log(np.maximum(pb, 1e-30))), axis=-1)
    m["kl_mean"] = float(kl.mean())
    m["kl_max"] = float(kl.max())
    top1 = float(np.mean(np.argmax(a, axis=-1) == np.argmax(b, axis=-1)))
    k5 = min(5, a.shape[-1])
    top5_a = np.argpartition(-a, k5 - 1, axis=-1)[:, :k5]
    top5_b = np.argpartition(-b, k5 - 1, axis=-1)[:, :k5]
    # top-5 agreement: fraction of positions where the two top-5 sets
    # are identical; top5_mean_overlap keeps the softer graded signal.
    overlap = np.array([len(set(x) & set(y)) / k5
                        for x, y in zip(top5_a, top5_b)])
    m["top1_agreement"] = top1
    m["top5_agreement"] = float(np.mean(overlap == 1.0))
    m["top5_mean_overlap"] = float(overlap.mean())

    ok = True
    ok &= _check(report, "logit_max_abs", m["logit_max_abs"],
                 tol["logit_max_abs"], "max")
    ok &= _check(report, "logit_rmse", m["logit_rmse"],
                 tol["logit_rmse"], "max")
    ok &= _check(report, "logit_cosine_min", m["logit_cosine_min"],
                 tol["logit_cosine_min"], "min")
    ok &= _check(report, "kl_max", m["kl_max"], tol["kl_max"], "max")
    ok &= _check(report, "top1_agreement", m["top1_agreement"],
                 tol["top1_agreement_min"], "min")
    ok &= _check(report, "top5_agreement", m["top5_agreement"],
                 tol["top5_agreement_min"], "min")

    # --- EOT probability ------------------------------------------------
    if "eot_prob" in ref and "eot_prob" in other:
        eot_err = float(np.abs(ref["eot_prob"].astype(np.float64)
                               - other["eot_prob"].astype(np.float64)).max())
        m["eot_prob_max_abs"] = eot_err
        ok &= _check(report, "eot_prob_max_abs", eot_err,
                     tol["eot_prob_max_abs"], "max")
    else:
        report["missing_evidence"].append(
            "eot_prob (absent on "
            + ("ref" if "eot_prob" not in ref else "other") + " side)")

    # --- per-layer residual norms: locate first divergence --------------
    if "residual_norms" in ref and "residual_norms" in other:
        ra, rb = ref["residual_norms"], other["residual_norms"]
        if ra.shape == rb.shape:
            per_layer = np.abs(ra.astype(np.float64)
                               - rb.astype(np.float64)).max(axis=-1)
            m["residual_norm_max_abs"] = float(per_layer.max())
            m["residual_norm_per_layer_max_abs"] = [float(x) for x in per_layer]
            over = np.nonzero(per_layer > tol["residual_norm_max_abs"])[0]
            report["first_divergence_layer"] = int(over[0]) if len(over) else None
            ok &= _check(report, "residual_norm_max_abs",
                         m["residual_norm_max_abs"],
                         tol["residual_norm_max_abs"], "max")
        else:
            report["missing_evidence"].append(
                f"residual_norms shape mismatch {ra.shape} vs {rb.shape}")
    else:
        report["missing_evidence"].append(
            "residual_norms (absent on "
            + ("ref" if "residual_norms" not in ref else "other") + " side)")
        if tol.get("require_residual_norms"):
            report["invalid_reasons"].append(
                "residual_norms required by the tolerance table but absent")

    # --- routing evidence -------------------------------------------------
    if "expert_ids" in ref and "expert_ids" in other:
        ea, eb = ref["expert_ids"], other["expert_ids"]
        if ea.shape == eb.shape:
            la, ta, _ka = ea.shape
            mismatches = []
            n_pos = 0
            n_agree = 0
            for l in range(la):
                for t in range(ta):
                    sa = {int(x) for x in ea[l, t] if x >= 0}
                    sb = {int(x) for x in eb[l, t] if x >= 0}
                    n_pos += 1
                    if sa == sb:
                        n_agree += 1
                    elif len(mismatches) < _MISMATCH_CAP:
                        mismatches.append([int(l), int(t)])
            m["expert_agreement"] = n_agree / max(n_pos, 1)
            m["expert_mismatch_count"] = la * ta - n_agree
            report["expert_mismatch_positions"] = mismatches
            mass_a = np.where(ea >= 0, ref["expert_probs"], 0.0) \
                .astype(np.float64).sum(axis=-1)
            mass_b = np.where(eb >= 0, other["expert_probs"], 0.0) \
                .astype(np.float64).sum(axis=-1)
            m["expert_mass_max_abs"] = float(np.abs(mass_a - mass_b).max())
            ok &= _check(report, "expert_agreement", m["expert_agreement"],
                         tol["expert_agreement_min"], "min")
            ok &= _check(report, "expert_mass_max_abs",
                         m["expert_mass_max_abs"],
                         tol["expert_mass_max_abs"], "max")
        else:
            report["missing_evidence"].append(
                f"expert_ids shape mismatch {ea.shape} vs {eb.shape}")
    else:
        report["missing_evidence"].append(
            "expert routing (absent on "
            + ("ref" if "expert_ids" not in ref else "other") + " side)")
        if tol.get("require_routing"):
            report["invalid_reasons"].append(
                "expert routing required by the tolerance table but absent")

    if report["invalid_reasons"]:
        report["verdict"] = "INVALID"
    elif not ok:
        report["verdict"] = "FAIL"
    if not math.isfinite(m["logit_max_abs"]):
        report["verdict"] = "INVALID"
        report["invalid_reasons"].append("non-finite logits in a dump")
    return report


def compare_three(a: dict, b: dict, c: dict | None = None,
                  tol_ab: dict | None = None,
                  tol_bc: dict | None = None) -> dict:
    """The full Gate 0 parity report: A->B (implementation) and, when a
    C dump is given, B->C (quantization). The combined verdict is the
    worst of the pairs (INVALID > FAIL > PASS)."""
    report_ab = compare_dumps(a, b, tol_ab, pair="A->B")
    out: dict = {"pairs": {"A->B": report_ab}, "verdict": report_ab["verdict"]}
    if c is not None:
        report_bc = compare_dumps(b, c, tol_bc, pair="B->C")
        out["pairs"]["B->C"] = report_bc
        rank = {"PASS": 0, "FAIL": 1, "INVALID": 2}
        if rank[report_bc["verdict"]] > rank[out["verdict"]]:
            out["verdict"] = report_bc["verdict"]
    return out


def format_report(report: dict) -> str:
    """Human-readable rendering of a :func:`compare_three` report."""
    lines = [f"Gate 0 parity: overall verdict {report['verdict']}"]
    for pair, r in report["pairs"].items():
        what = ("implementation correctness" if pair == "A->B"
                else "quantization effect")
        lines.append(f"  {pair} ({what}): {r['verdict']}")
        for name, chk in r["checks"].items():
            mark = "ok " if chk["pass"] else "BREACH"
            lines.append(f"    [{mark}] {name}: {chk['value']:.6g} "
                         f"(limit {chk['limit']:.6g})")
        if r["first_divergence_layer"] is not None:
            lines.append(f"    first residual divergence at layer "
                         f"{r['first_divergence_layer']}")
        for note in r["missing_evidence"]:
            lines.append(f"    missing evidence: {note}")
        for reason in r["invalid_reasons"]:
            lines.append(f"    INVALID: {reason}")
    return "\n".join(lines)
