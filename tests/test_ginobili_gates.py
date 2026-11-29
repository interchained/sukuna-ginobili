"""Lane A: ginobili.gates 0-5 + held-out tripwire on tiny CPU models."""
import copy
from types import SimpleNamespace

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from ginobili.config import GinobiliConfig
from ginobili.data import EXPERTS, collate, expert_target
from ginobili.gates import (gate0_identity, gate1_awakening, gate2_ablation,
                            gate3_collaboration, gate4_context,
                            gate5_generation, heldout_tripwire,
                            summarize_verdicts)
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


def test_gate3_forces_fixed_k_under_widening_config():
    # Regression (audit S2): with an ambient config that widens on any
    # uncertainty, Gate 3 must still serve exactly the requested k in
    # both arms -- run 1's "k=1" arm silently widened to full court.
    cfg = GinobiliConfig(expert_intermediate=32, widen_threshold=0.99)
    torch.manual_seed(4)
    model, _ = build_grafted_model(tiny_config(), cfg)
    for idx in (0, 2, 5):
        wake_expert(model, idx, scale=0.3, seed=10 + idx)
    batches = [generic_batch(seed=21), generic_batch(seed=22)]
    verdict = gate3_collaboration(model, batches, k_full=6, k_single=1)
    assert verdict["metrics"]["effective_k_single"] == [1]
    assert verdict["metrics"]["effective_k_full"] == [6]
    assert verdict["details"]["fixed_k_verified"] is True
    assert verdict["details"]["widen_threshold_forced"] == 0.0
    # The ambient config value is restored afterwards, untouched.
    for _, bank in iter_banks(model):
        assert bank.config.widen_threshold == 0.99
    # Sanity: outside the gate, that same config really would widen k=1.
    set_top_k(model, 1)
    try:
        batch = batches[0]
        with torch.no_grad():
            model(input_ids=batch["input_ids"])
        served = set()
        for layer in model.model.layers:
            served.update(
                int(v) for v in layer.mlp.last_routing["k"].flatten().tolist())
    finally:
        set_top_k(model, None)
    assert max(served) > 1


def test_gate3_honest_fixed_k_passes_when_loss_condition_holds():
    # Control for the fail-closed verdict: with honest fixed-k routing
    # and the full arm's loss below the single arm's, Gate 3 passes.
    model = grafted(seed=0)
    for idx in (0, 2, 5):
        wake_expert(model, idx, scale=0.3, seed=10 + idx)
    batches = [generic_batch(seed=21), generic_batch(seed=22),
               generic_batch(seed=23)]
    verdict = gate3_collaboration(model, batches, k_full=6, k_single=1)
    assert verdict["metrics"]["effective_k_full"] == [6]
    assert verdict["metrics"]["effective_k_single"] == [1]
    assert verdict["details"]["fixed_k_verified"] is True
    assert verdict["metrics"]["loss_k_full"] < verdict["metrics"]["loss_k_single"]
    assert verdict["pass"] is True


def test_gate3_fails_closed_when_widening_sneaks_into_later_batch():
    # Regression (Oracle review of PR #7): the verdict must fail closed
    # on the fixed-k verification, and the readback must cover every
    # batch. Here widening sneaks back on for ONLY the full arm's last
    # batch (a forward hook flips the shared config's threshold after
    # the second forward, restoring it before the single arm) -- a
    # first-batch-only readback would see a clean k=6. The full arm's
    # loss still beats the single arm's, so under the old verdict
    # (loss comparison alone) this gate would have gone green.
    model = grafted(seed=0)
    for idx in (0, 2, 5):
        wake_expert(model, idx, scale=0.3, seed=10 + idx)
    batches = [generic_batch(seed=21), generic_batch(seed=22),
               generic_batch(seed=23)]
    configs, seen = [], set()
    for _, bank in iter_banks(model):
        if id(bank.config) not in seen:
            seen.add(id(bank.config))
            configs.append(bank.config)
    forwards = {"n": 0}

    def sneak_widening(module, args, output):
        forwards["n"] += 1
        if forwards["n"] == len(batches) - 1:
            for cfg in configs:
                cfg.widen_threshold = 0.99
        elif forwards["n"] == len(batches):
            for cfg in configs:
                cfg.widen_threshold = 0.0

    handle = model.register_forward_hook(sneak_widening)
    try:
        verdict = gate3_collaboration(model, batches, k_full=6, k_single=1)
    finally:
        handle.remove()
    # The loss condition held -- the fail comes from verification alone.
    assert verdict["metrics"]["loss_k_full"] < verdict["metrics"]["loss_k_single"]
    # The later batch's widening was caught; the single arm stayed honest.
    assert verdict["metrics"]["effective_k_full"] != [6]
    assert max(verdict["metrics"]["effective_k_full"]) > 6
    assert verdict["metrics"]["effective_k_single"] == [1]
    assert verdict["details"]["fixed_k_verified"] is False
    assert verdict["pass"] is False
    # The ambient config value survived the gate untouched.
    for _, bank in iter_banks(model):
        assert bank.config.widen_threshold == 0.0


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


# ------------------------------------------------------- held-out tripwire

def test_tripwire_zero_init_delta_is_zero():
    # At zero-init the graft IS the base (Gate 0's premise): the
    # tripwire must see delta exactly ~0 and pass at any sane margin.
    model = grafted(seed=7)
    batches = [generic_batch(seed=31), generic_batch(seed=32)]
    verdict = heldout_tripwire(model, batches)
    assert verdict["gate"] == "tripwire"
    m = verdict["metrics"]
    assert abs(m["delta"]) < 1e-6
    assert abs(m["grafted_lm_loss"] - m["base_lm_loss"]) < 1e-6
    assert m["margin"] == GINO.heldout_tripwire_margin
    assert verdict["pass"] is True
    # No ablation hooks left behind.
    for _, bank in iter_banks(model):
        for expert in bank.experts:
            assert len(expert._forward_hooks) == 0


def test_tripwire_margin_logic_on_awake_model():
    model = grafted(seed=7)
    for idx in (0, 2, 5):
        wake_expert(model, idx, scale=1.0, seed=20 + idx)
    batches = [generic_batch(seed=31), generic_batch(seed=32)]
    live = heldout_tripwire(model, batches)
    m = live["metrics"]
    assert m["delta"] == m["grafted_lm_loss"] - m["base_lm_loss"]
    assert m["delta"] != 0.0
    assert live["pass"] == (m["delta"] <= m["margin"])
    # An impossible margin fails; an unbounded one passes: the verdict
    # is purely delta vs margin on identical batches.
    assert heldout_tripwire(model, batches, margin=-1e9)["pass"] is False
    assert heldout_tripwire(model, batches, margin=1e9)["pass"] is True


def test_tripwire_margin_defaults_from_bank_config():
    cfg = GinobiliConfig(expert_intermediate=32,
                         heldout_tripwire_margin=-1e9)
    torch.manual_seed(7)
    model, _ = build_grafted_model(tiny_config(), cfg)
    verdict = heldout_tripwire(model, [generic_batch(seed=31)])
    assert verdict["metrics"]["margin"] == -1e9
    assert verdict["pass"] is False  # delta 0.0 still exceeds -1e9


def test_tripwire_empty_batches_fail_cleanly():
    verdict = heldout_tripwire(grafted(), [])
    assert verdict["pass"] is False
    assert verdict["details"]["reason"] == "no eval batches"


# ---------------------------------------------------------------- Gate 5

EOS = 2


class ScriptedModel(torch.nn.Module):
    """A next-token lookup table dressed as a causal LM.

    ``transitions`` maps the last input token to the next token; the
    returned logits put all mass on that token. Lets the gate-5 tests
    script exact generation behaviour (clean stop, no stop, instant
    stop, loop) that a random tiny transformer cannot be made to emit
    deterministically.
    """

    def __init__(self, transitions, vocab=64, default=0):
        super().__init__()
        self.transitions = dict(transitions)
        self.vocab = vocab
        self.default = default
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    def forward(self, input_ids, labels=None):
        batch, seq = input_ids.shape
        logits = torch.full((batch, seq, self.vocab), -10.0)
        for row in range(batch):
            nxt = self.transitions.get(int(input_ids[row, -1]), self.default)
            logits[row, -1, nxt] = 10.0
        loss = torch.tensor(0.0) if labels is not None else None
        return SimpleNamespace(logits=logits, loss=loss)


def test_gate5_pass_on_clean_terminating_chain():
    model = ScriptedModel({10: 11, 11: 12, 12: EOS})
    verdict = gate5_generation(model, [[10]], eos_id=EOS, max_new_tokens=16)
    assert verdict["gate"] == 5
    assert verdict["pass"] is True
    per = verdict["details"]["per_prompt"][0]
    assert per["tokens"] == [11, 12, EOS]
    assert per["emitted_eos"] is True
    assert per["immediate_eos"] is False
    assert per["degenerate_loop"] is False
    assert verdict["metrics"]["eos_fraction"] == 1.0


def test_gate5_fail_when_model_never_stops():
    # Run 1's failure mode, scripted: distinct tokens forever, no EOS.
    model = ScriptedModel({t: t + 1 for t in range(10, 60)}, default=60)
    verdict = gate5_generation(model, [[10]], eos_id=EOS, max_new_tokens=16)
    per = verdict["details"]["per_prompt"][0]
    assert per["emitted_eos"] is False
    assert per["degenerate_loop"] is False
    assert per["length"] == 16
    assert verdict["pass"] is False


def test_gate5_fail_on_immediate_eos():
    model = ScriptedModel({10: EOS})
    verdict = gate5_generation(model, [[10]], eos_id=EOS, max_new_tokens=16)
    per = verdict["details"]["per_prompt"][0]
    assert per["immediate_eos"] is True
    assert verdict["pass"] is False


def test_gate5_fail_on_repetition_loop():
    model = ScriptedModel({10: 11, 11: 12, 12: 11})
    verdict = gate5_generation(model, [[10]], eos_id=EOS, max_new_tokens=32)
    per = verdict["details"]["per_prompt"][0]
    assert per["degenerate_loop"] is True
    assert per["max_ngram_repeats"] > 3
    assert verdict["pass"] is False


def test_gate5_all_prompts_must_pass():
    model = ScriptedModel({10: 11, 11: EOS, 20: 21, 21: 22, 22: 21})
    verdict = gate5_generation(model, [[10], [20]], eos_id=EOS,
                               max_new_tokens=16)
    assert verdict["metrics"]["num_passed"] == 1
    assert verdict["pass"] is False


def test_gate5_real_model_mechanics():
    model = grafted(seed=8)
    prompt = torch.randint(0, 256, (10,))
    verdict = gate5_generation(model, [prompt], eos_id=EOS,
                               max_new_tokens=8)
    assert verdict["gate"] == 5
    assert isinstance(verdict["pass"], bool)
    per = verdict["details"]["per_prompt"][0]
    assert 1 <= per["length"] <= 8
    assert per["tokens"][-1] == EOS or per["length"] == 8
    # Model restored to its prior mode (train by default).
    assert model.training is True


# ------------------------------------------------------- verdict taxonomy

def _tamper_routing(model, layer_idx, mode, on_calls):
    """Compromise one bank's routing telemetry on chosen forwards.

    The wrapped forward still computes honestly (the losses are real);
    only the recorded ``last_routing`` is afterwards cleared
    (``mode="missing"``) or rolled back to the previous forward's
    object (``mode="stale"``). Returns a restore function.
    """
    core = model.model if hasattr(model, "model") else model
    mlp = core.layers[layer_idx].mlp
    orig_forward = mlp.forward
    state = {"calls": 0}

    def wrapped(z, **kwargs):
        prev = mlp.last_routing
        out = orig_forward(z, **kwargs)
        state["calls"] += 1
        if state["calls"] in on_calls:
            mlp.last_routing = None if mode == "missing" else prev
        return out

    mlp.forward = wrapped

    def restore():
        mlp.forward = orig_forward

    return restore


def _gate3_ready_model():
    model = grafted(seed=0)
    for idx in (0, 2, 5):
        wake_expert(model, idx, scale=0.3, seed=10 + idx)
    return model


def _gate3_batches():
    return [generic_batch(seed=21), generic_batch(seed=22),
            generic_batch(seed=23)]


def test_taxonomy_gate3_invalid_when_bank_evidence_missing_one_batch():
    # (a) The full arm's loss genuinely beats the single arm's, but
    # bank 0 produced no routing evidence for the second batch: the
    # old union-of-k readback would have seen k=6 from the other
    # batches and passed this. Under the taxonomy it is INVALID.
    model = _gate3_ready_model()
    restore = _tamper_routing(model, 0, "missing", on_calls={2})
    try:
        verdict = gate3_collaboration(model, _gate3_batches(),
                                      k_full=6, k_single=1)
    finally:
        restore()
    assert verdict["metrics"]["loss_k_full"] < verdict["metrics"]["loss_k_single"]
    assert verdict["status"] == "INVALID"
    assert verdict["pass"] is False
    assert verdict["details"]["integrity"]["verified"] is False
    assert verdict["details"]["fixed_k_verified"] is False
    ev = verdict["details"]["routing_evidence"]["full"]
    assert ev["evidence_complete"] is False
    assert ev["per_batch"][0]["missing_banks"] == []
    assert ev["per_batch"][1]["missing_banks"] == [0]
    assert ev["per_batch"][1]["bank_ks"][1] == [6]
    # The single arm's evidence stayed complete and fresh.
    assert verdict["details"]["routing_evidence"]["single"]["evidence_complete"] is True


def test_taxonomy_gate3_invalid_when_bank_evidence_stale_one_batch():
    # (b) Same shape, but the bank's telemetry for batch 2 is the
    # object written by batch 1's forward: present, plausible, and
    # stale. Freshness is per bank per batch, so this is INVALID too.
    model = _gate3_ready_model()
    restore = _tamper_routing(model, 0, "stale", on_calls={2})
    try:
        verdict = gate3_collaboration(model, _gate3_batches(),
                                      k_full=6, k_single=1)
    finally:
        restore()
    assert verdict["metrics"]["loss_k_full"] < verdict["metrics"]["loss_k_single"]
    assert verdict["status"] == "INVALID"
    assert verdict["pass"] is False
    ev = verdict["details"]["routing_evidence"]["full"]
    assert ev["evidence_complete"] is False
    assert ev["per_batch"][1]["stale_banks"] == [0]
    assert ev["per_batch"][1]["missing_banks"] == []
    assert ev["per_batch"][2]["stale_banks"] == []


class NaNLossModel(torch.nn.Module):
    """Stub LM whose loss is NaN: the measurement itself is broken."""

    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.layers = []  # no grafted layers for iter_banks to walk

    def forward(self, input_ids, labels=None):
        return SimpleNamespace(logits=None, loss=torch.tensor(float("nan")))


def test_taxonomy_nonfinite_loss_is_invalid_gate4_and_tripwire():
    # (c) A non-finite loss is a compromised measurement, not a
    # legitimate architectural failure: INVALID, never FAIL.
    def make_batch(length):
        return generic_batch(seed=100 + length, seq_len=length,
                             batch_size=1)

    v4 = gate4_context(NaNLossModel(), make_batch, lengths=(16, 64))
    assert v4["status"] == "INVALID"
    assert v4["pass"] is False
    assert v4["metrics"]["all_finite"] is False

    vt = heldout_tripwire(NaNLossModel(), [generic_batch(seed=31)])
    assert vt["status"] == "INVALID"
    assert vt["pass"] is False
    assert vt["metrics"]["delta"] != vt["metrics"]["delta"]  # NaN retained


def test_taxonomy_nonfinite_loss_is_invalid_gate2():
    # (c) Gate 2 with complete data for every expert: without the NaN
    # this exact setup is an honest FAIL (zero-init experts earn
    # nothing); a single non-finite supplied loss makes it INVALID.
    model = grafted(seed=2)
    batches = {name: [make_batch_for_expert(name, seed=11)]
               for name in EXPERTS}
    control = gate2_ablation(model, batches, threshold=0.0)
    assert control["status"] == "FAIL"
    assert control["pass"] is False

    verdict = gate2_ablation(
        model, batches,
        base_loss_by_expert={"Syntax": float("nan")}, threshold=0.0)
    assert verdict["status"] == "INVALID"
    assert verdict["pass"] is False
    delta = verdict["details"]["per_expert"]["Syntax"]["delta"]
    assert delta != delta  # the NaN measurement is retained, not hidden


def test_taxonomy_status_on_honest_verdicts():
    # (d) Honest controls keep their plain meanings: PASS when the
    # criterion holds on sound evidence, FAIL when it does not.
    torch.manual_seed(0)
    stock = LlamaForCausalLM(tiny_config())
    grafted_copy = copy.deepcopy(stock)
    graft_model(grafted_copy, GINO)
    v0 = gate0_identity(stock, grafted_copy,
                        [torch.randint(0, 256, (8,))])
    assert v0["status"] == "PASS" and v0["pass"] is True
    assert v0["details"]["integrity"] == {"verified": True, "problems": []}

    v1 = gate1_awakening(grafted())
    assert v1["status"] == "FAIL" and v1["pass"] is False
    assert v1["details"]["integrity"]["verified"] is True

    v3 = gate3_collaboration(_gate3_ready_model(), _gate3_batches(),
                             k_full=6, k_single=1)
    assert v3["status"] == "PASS" and v3["pass"] is True
    assert v3["details"]["routing_evidence"]["full"]["evidence_complete"] is True

    v5 = gate5_generation(
        ScriptedModel({t: t + 1 for t in range(10, 60)}, default=60),
        [[10]], eos_id=EOS, max_new_tokens=8)
    assert v5["status"] == "FAIL" and v5["pass"] is False

    # No evidence at all is INVALID, not FAIL.
    assert gate3_collaboration(grafted(), [])["status"] == "INVALID"
    assert heldout_tripwire(grafted(), [])["status"] == "INVALID"
    assert gate5_generation(grafted(), [], eos_id=EOS)["status"] == "INVALID"


def test_summarize_verdicts_excludes_invalid_but_retains_measurements():
    # (e) Aggregation: INVALID counts in neither the numerator nor
    # the denominator of the pass rate, but its record -- metrics
    # included -- is retained for forensics.
    awake = grafted()
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for _, bank in iter_banks(awake):
            for expert in bank.experts:
                w = expert.down_proj.weight
                w.add_(torch.randn(w.shape, generator=g) * 0.01)
    pass_result = gate1_awakening(awake)
    assert pass_result["status"] == "PASS"
    fail_result = gate1_awakening(grafted())
    assert fail_result["status"] == "FAIL"

    model = _gate3_ready_model()
    restore = _tamper_routing(model, 0, "missing", on_calls={2})
    try:
        invalid_result = gate3_collaboration(model, _gate3_batches(),
                                             k_full=6, k_single=1)
    finally:
        restore()
    assert invalid_result["status"] == "INVALID"

    summary = summarize_verdicts([pass_result, fail_result, invalid_result])
    assert summary["counts"] == {"PASS": 1, "FAIL": 1, "INVALID": 1}
    assert summary["admissible"] == 2
    assert summary["passed"] == 1
    assert summary["pass_rate"] == 0.5
    assert summary["overall_pass"] is False
    assert len(summary["invalid"]) == 1
    inv = summary["invalid"][0]
    assert inv["gate"] == 3
    assert inv["metrics"]["loss_k_full"] is not None
    assert inv["metrics"]["loss_k_single"] is not None
    assert inv["details"]["routing_evidence"]["full"]["per_batch"][1]["missing_banks"] == [0]

    clean = summarize_verdicts([pass_result])
    assert clean["overall_pass"] is True and clean["pass_rate"] == 1.0
    empty = summarize_verdicts([])
    assert empty["pass_rate"] is None and empty["overall_pass"] is False
