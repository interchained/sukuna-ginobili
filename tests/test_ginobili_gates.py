"""Lane A: ginobili.gates 0-4 on a tiny CPU model (deterministic seeds)."""
import copy

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from ginobili.config import GinobiliConfig
from ginobili.data import EXPERTS, collate, expert_target
from ginobili.gates import (gate0_identity, gate1_awakening, gate2_ablation,
                            gate3_collaboration, gate4_context)
from ginobili.graft import graft_model, iter_banks, set_top_k
from ginobili.model import build_grafted_model
from ginobili.train import expert_weight_movement

GINO = GinobiliConfig(expert_intermediate=32)


def tiny_config():
    return LlamaConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                       num_attention_heads=4, num_key_value_heads=2, vocab_size=256)


def grafted(seed=0):
    torch.manual_seed(seed)
    model, _ = build_grafted_model(tiny_config(), GINO)
    return model


def make_batch_for_expert(expert_name, seed=0, seq_len=12, batch_size=2):
    g = torch.Generator().manual_seed(seed)
    record_target = expert_target({"experts": [expert_name]})
    items = []
    for _ in range(batch_size):
        ids = torch.randint(0, 256, (seq_len,), generator=g).tolist()
        items.append({"input_ids": ids, "labels": list(ids),
                      "expert_target": record_target})
    return collate(items)


def generic_batch(seed=1, seq_len=12, batch_size=2):
    return make_batch_for_expert("Syntax", seed=seed, seq_len=seq_len,
                                 batch_size=batch_size)


def wake_expert(model, expert_idx, scale=0.5, seed=3):
    """Give one expert real down_proj weights in every bank."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, bank in iter_banks(model):
            w = bank.experts[expert_idx].down_proj.weight
            w.copy_(torch.randn(w.shape, generator=g) * scale)


# ---------------------------------------------------------------- Gate 0

def test_gate0_pass_at_zero_init():
    torch.manual_seed(0)
    stock = LlamaForCausalLM(tiny_config())
    grafted_copy = copy.deepcopy(stock)
    graft_model(grafted_copy, GINO)
    prompts = [torch.randint(0, 256, (8,)), torch.randint(0, 256, (16,))]
    verdict = gate0_identity(stock, grafted_copy, prompts)
    assert verdict["gate"] == 0
    assert verdict["pass"] is True
    assert verdict["metrics"]["max_abs_diff"] == 0.0
    assert verdict["metrics"]["num_prompts"] == 2


def test_gate0_fail_after_perturbing_expert():
    model = grafted()
    torch.manual_seed(0)
    stock = LlamaForCausalLM(tiny_config())
    # Rebuild a matched pair: grafted() used seed 0 for the backbone too,
    # but use the dedicated matched-pair path below for exactness.
    torch.manual_seed(0)
    stock = LlamaForCausalLM(tiny_config())
    grafted_copy = copy.deepcopy(stock)
    graft_model(grafted_copy, GINO)
    with torch.no_grad():
        for _, bank in iter_banks(grafted_copy):
            bank.experts[0].down_proj.weight.add_(0.1)
    prompts = [torch.randint(0, 256, (8,))]
    verdict = gate0_identity(stock, grafted_copy, prompts)
    assert verdict["pass"] is False
    assert verdict["metrics"]["max_abs_diff"] > 0.0


# ---------------------------------------------------------------- Gate 1

def test_gate1_fail_at_init():
    model = grafted()
    verdict = gate1_awakening(model)
    assert verdict["gate"] == 1
    assert verdict["pass"] is False
    assert all(v == 0.0 for v in verdict["details"]["movement"].values())
    assert verdict["metrics"]["num_awake"] == 0


def test_gate1_pass_after_noise():
    model = grafted()
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for _, bank in iter_banks(model):
            for expert in bank.experts:
                w = expert.down_proj.weight
                w.add_(torch.randn(w.shape, generator=g) * 0.01)
    verdict = gate1_awakening(model)
    assert verdict["pass"] is True
    assert verdict["metrics"]["num_awake"] == 12
    assert verdict["metrics"]["min_movement"] > 0.0
    # And it agrees with the raw readout.
    assert verdict["details"]["movement"] == expert_weight_movement(model)


# ---------------------------------------------------------------- Gate 2

def test_gate2_mechanics_and_no_eval_data():
    model = grafted(seed=2)
    # Wake Syntax (index 2) so ablating it must change the loss.
    wake_expert(model, EXPERTS.index("Syntax"))
    batch = make_batch_for_expert("Syntax", seed=11)
    weights_before = [bank.experts[2].down_proj.weight.clone()
                      for _, bank in iter_banks(model)]

    verdict = gate2_ablation(model, {"Syntax": [batch]}, threshold=0.0)
    assert verdict["gate"] == 2
    per = verdict["details"]["per_expert"]
    # Syntax has data: a real delta was measured.
    assert per["Syntax"]["delta"] is not None
    assert per["Syntax"]["loss_with"] != per["Syntax"]["loss_without"]
    # Everyone else: explicitly marked, overall pass is False.
    for name in EXPERTS:
        if name != "Syntax":
            assert per[name]["earned"] is False
            assert per[name]["reason"] == "no eval data"
    assert verdict["pass"] is False
    assert verdict["metrics"]["num_experts"] == 12
    # Hooks mutated nothing: weights are byte-identical afterwards.
    for (_, bank), before in zip(iter_banks(model), weights_before):
        assert torch.equal(bank.experts[2].down_proj.weight, before)
    # No hooks left behind.
    for _, bank in iter_banks(model):
        for expert in bank.experts:
            assert len(expert._forward_hooks) == 0


def test_gate2_earned_threshold_logic():
    model = grafted(seed=2)
    wake_expert(model, EXPERTS.index("Syntax"), scale=1.0)
    batch = make_batch_for_expert("Syntax", seed=11)
    # A threshold above any plausible delta -> not earned.
    strict = gate2_ablation(model, {"Syntax": [batch]}, threshold=1e9)
    assert strict["details"]["per_expert"]["Syntax"]["earned"] is False
    # Precomputed base loss is honoured.
    live = gate2_ablation(model, {"Syntax": [batch]}, threshold=0.0)
    delta = live["details"]["per_expert"]["Syntax"]["delta"]
    supplied = gate2_ablation(
        model, {"Syntax": [batch]},
        base_loss_by_expert={"Syntax": live["details"]["per_expert"]["Syntax"]["loss_with"]},
        threshold=0.0)
    assert abs(supplied["details"]["per_expert"]["Syntax"]["delta"] - delta) < 1e-9


def test_gate2_none_input_marks_all_no_data():
    model = grafted()
    verdict = gate2_ablation(model, None)
    assert verdict["pass"] is False
    assert all(v["reason"] == "no eval data"
               for v in verdict["details"]["per_expert"].values())


# ---------------------------------------------------------------- Gate 3

def test_gate3_mechanics_and_k_restored():
    model = grafted(seed=4)
    # Wake several experts so k actually changes the output.
    for idx in (0, 2, 5):
        wake_expert(model, idx, scale=0.3, seed=10 + idx)
    batches = [generic_batch(seed=21), generic_batch(seed=22)]
    verdict = gate3_collaboration(model, batches, k_full=6, k_single=1)
    assert verdict["gate"] == 3
    assert isinstance(verdict["pass"], bool)
    assert verdict["metrics"]["loss_k_full"] is not None
    assert verdict["metrics"]["loss_k_single"] is not None
    assert verdict["metrics"]["loss_k_full"] != verdict["metrics"]["loss_k_single"]
    assert verdict["metrics"]["improvement"] == (
        verdict["metrics"]["loss_k_single"] - verdict["metrics"]["loss_k_full"])
    # k override restored to None on every bank.
    for _, bank in iter_banks(model):
        assert bank.force_top_k is None


def test_gate3_empty_batches_fail_cleanly():
    verdict = gate3_collaboration(grafted(), [])
    assert verdict["pass"] is False
    assert verdict["details"]["reason"] == "no eval batches"


# ---------------------------------------------------------------- Gate 4

def test_gate4_mechanics():
    model = grafted(seed=6)

    def make_batch(length):
        return generic_batch(seed=100 + length, seq_len=length, batch_size=2)

    verdict = gate4_context(model, make_batch, lengths=(16, 64, 256),
                            max_growth=2.0)
    assert verdict["gate"] == 4
    losses = verdict["metrics"]["losses_by_length"]
    assert set(losses) == {"16", "64", "256"}
    assert all(isinstance(v, float) and v == v and abs(v) != float("inf")
               for v in losses.values())
    assert verdict["metrics"]["all_finite"] is True
    # Model restored to its prior mode (it was in train mode by default).
    assert model.training is True


def test_gate4_tight_growth_bound_is_enforced():
    model = grafted(seed=6)

    def make_batch(length):
        return generic_batch(seed=100 + length, seq_len=length, batch_size=1)

    # max_growth = -0.999 demands the long loss collapse to ~0: must fail
    # unless the (deterministic) losses happen to satisfy it; assert the
    # verdict is consistent with its own recorded numbers either way.
    verdict = gate4_context(model, make_batch, lengths=(16, 256),
                            max_growth=-0.999)
    losses = verdict["metrics"]["losses_by_length"]
    expected = losses["256"] <= losses["16"] * (1 - 0.999)
    assert verdict["pass"] == expected
