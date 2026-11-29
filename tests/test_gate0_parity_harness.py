"""Gate 0 parity harness: fixture-driven tests for ginobili.parity.

The comparison engine is exercised on synthetic dumps with known
properties; the A-side producer is smoke-tested on the repo's tiny
grafted model. No llama.cpp run is claimed or simulated here: B/C
dumps in these tests are hand-built fixtures in the documented dump
format, which is exactly what a runtime-side producer will emit.
"""
import numpy as np
import pytest
import torch
from transformers import LlamaConfig

from ginobili import GinobiliConfig, build_grafted_model
from ginobili.parity import (compare_dumps, compare_three, dump_from_model,
                             load_dump, make_dump, save_dump)

T, V, L, K, E = 6, 50, 3, 2, 4
EOT = 3


def synthetic_dump(seed=0):
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, 2, size=(T, V)).astype(np.float32)
    probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    expert_ids = rng.integers(0, E, size=(L, T, K)).astype(np.int32)
    expert_probs = rng.random((L, T, K)).astype(np.float32) * 0.4
    return make_dump(
        input_ids=[10, 11, 12, 13, 14, 15],
        logits=logits,
        eot_prob=probs[:, EOT],
        residual_norms=rng.random((L, T)).astype(np.float32) + 1.0,
        expert_ids=expert_ids,
        expert_probs=expert_probs,
        side="A", label="fixture", eot_id=EOT, k=K,
    )


def clone(dump):
    out = {}
    for key, val in dump.items():
        out[key] = dict(val) if key == "meta" else val.copy()
    return out


def test_identical_dumps_pass_both_pairs():
    a = synthetic_dump()
    report = compare_three(a, clone(a), clone(a))
    assert report["verdict"] == "PASS"
    for pair in ("A->B", "B->C"):
        r = report["pairs"][pair]
        assert r["verdict"] == "PASS"
        assert r["metrics"]["logit_max_abs"] == 0.0
        assert r["metrics"]["logit_rmse"] == 0.0
        assert r["metrics"]["kl_max"] == 0.0
        assert r["metrics"]["top1_agreement"] == 1.0
        assert r["metrics"]["top5_agreement"] == 1.0
        assert r["metrics"]["expert_agreement"] == 1.0
        assert r["first_divergence_layer"] is None
        assert r["missing_evidence"] == []


def test_logit_perturbation_moves_metrics_and_flips_verdict():
    a = synthetic_dump()
    small = clone(a)
    small["logits"][2, 5] += 1e-5
    r_small = compare_dumps(a, small)
    assert r_small["metrics"]["logit_max_abs"] == pytest.approx(1e-5, rel=5e-3)
    assert r_small["metrics"]["logit_rmse"] > 0.0
    assert r_small["verdict"] == "PASS"  # inside strict tolerance

    big = clone(a)
    big["logits"][2, 5] += 2.0
    r_big = compare_dumps(a, big)
    assert r_big["metrics"]["logit_max_abs"] == pytest.approx(2.0, rel=1e-6)
    assert r_big["metrics"]["kl_max"] > r_small["metrics"]["kl_max"]
    assert r_big["checks"]["logit_max_abs"]["pass"] is False
    assert r_big["verdict"] == "FAIL"


def test_residual_divergence_identifies_first_layer():
    a = synthetic_dump()
    b = clone(a)
    b["residual_norms"][1] += 5.0  # layer 1 only; layer 0 stays identical
    r = compare_dumps(a, b)
    assert r["first_divergence_layer"] == 1
    per_layer = r["metrics"]["residual_norm_per_layer_max_abs"]
    assert per_layer[0] == 0.0
    assert per_layer[1] == pytest.approx(5.0)
    assert r["verdict"] == "FAIL"


def test_expert_id_mismatch_reported_with_positions():
    a = synthetic_dump()
    b = clone(a)
    # Replace the whole selected set at (layer 0, position 2).
    current = {int(x) for x in b["expert_ids"][0, 2]}
    replacement = [e for e in range(E) if e not in current][:K]
    assert len(replacement) == K
    b["expert_ids"][0, 2] = replacement
    r = compare_dumps(a, b)
    assert r["metrics"]["expert_agreement"] < 1.0
    assert r["metrics"]["expert_mismatch_count"] >= 1
    assert [0, 2] in r["expert_mismatch_positions"]
    assert r["verdict"] == "FAIL"  # strict preset requires agreement 1.0


def test_different_inputs_are_invalid_not_fail():
    a = synthetic_dump()
    b = clone(a)
    b["input_ids"] = b["input_ids"][::-1].copy()
    r = compare_dumps(a, b)
    assert r["verdict"] == "INVALID"
    assert any("input_ids" in reason for reason in r["invalid_reasons"])


def test_missing_routing_is_visible_and_can_be_required():
    a = synthetic_dump()
    b = clone(a)
    del b["expert_ids"], b["expert_probs"]
    r = compare_dumps(a, b)
    assert any("routing" in note for note in r["missing_evidence"])
    assert r["verdict"] == "PASS"  # noted, not required by default
    r_req = compare_dumps(a, b, tolerances={"require_routing": True})
    assert r_req["verdict"] == "INVALID"


def test_dump_roundtrip(tmp_path):
    a = synthetic_dump()
    path = tmp_path / "a.npz"
    save_dump(a, path)
    back = load_dump(path)
    assert np.array_equal(back["input_ids"], a["input_ids"])
    assert np.array_equal(back["logits"], a["logits"])
    assert np.array_equal(back["expert_ids"], a["expert_ids"])
    assert back["meta"]["format"] == "ginobili-parity-dump"
    assert compare_dumps(a, back)["verdict"] == "PASS"


def test_a_side_smoke_tiny_model():
    torch.manual_seed(0)
    cfg = LlamaConfig(hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, vocab_size=256)
    gcfg = GinobiliConfig(num_experts=4, top_k=2, expert_intermediate=32)
    model, _ = build_grafted_model(cfg, gcfg)
    tokens = [1, 5, 9, 42, 7, 7, 200, 3]
    dump = dump_from_model(model, tokens, k=2, eot_id=7, label="tiny-A")
    assert dump["logits"].shape == (len(tokens), 256)
    assert dump["residual_norms"].shape == (2, len(tokens))
    assert dump["expert_ids"].shape == (2, len(tokens), 2)
    assert dump["eot_prob"].shape == (len(tokens),)
    assert dump["meta"]["k"] == 2
    report = compare_three(dump, clone(dump), clone(dump))
    assert report["verdict"] == "PASS"
