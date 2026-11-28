"""Per-expert checkpoint shards: round-trip, subset restore, rollback,
optimizer slices, and integrity checks — all on the tiny grafted model."""
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from ginobili import EXPERTS, GinobiliConfig, graft_model
from ginobili.graft import iter_banks
from ginobili.shards import (apply_shards, load_shards, rollback_expert,
                             save_shards)
from ginobili.train import _routing_terms

GCFG = GinobiliConfig(expert_intermediate=32)


def tiny_grafted():
    torch.manual_seed(7)
    cfg = LlamaConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, vocab_size=256)
    model = LlamaForCausalLM(cfg)
    graft_model(model, GCFG)
    return model


def make_optimizer(model):
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                             lr=1e-3)


def expert_weights(model, name):
    """{layer: {proj: tensor clone, router_row: tensor clone}} for one expert."""
    idx = EXPERTS.index(name)
    out = {}
    for layer, bank in iter_banks(model):
        e = bank.experts[idx]
        out[layer] = {
            "gate_proj": e.gate_proj.weight.detach().clone(),
            "up_proj": e.up_proj.weight.detach().clone(),
            "down_proj": e.down_proj.weight.detach().clone(),
            "router_row": bank.router.weight[idx].detach().clone(),
        }
    return out


def assert_weights_equal(actual, expected):
    for layer, projs in expected.items():
        for proj, tensor in projs.items():
            assert torch.equal(actual[layer][proj], tensor), (layer, proj)


def scramble_experts(model, offset=1.0):
    with torch.no_grad():
        for _, bank in iter_banks(model):
            for e in bank.experts:
                e.gate_proj.weight.add_(offset)
                e.up_proj.weight.add_(offset)
                e.down_proj.weight.add_(offset)
            bank.router.weight.add_(offset)


def two_optimizer_steps(model, optimizer):
    ids = torch.randint(0, 256, (2, 12))
    targets = torch.zeros(2, 12)
    targets[:, 2] = 1.0  # Syntax
    for _ in range(2):
        out = model(input_ids=ids, labels=ids)
        sup, lb = _routing_terms(model, targets, GCFG)
        loss = out.loss + sup + GCFG.load_balance_weight * lb
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def test_shard_round_trip(tmp_path):
    model = tiny_grafted()
    optimizer = make_optimizer(model)
    ckpt = tmp_path / "ckpt"
    manifest = save_shards(ckpt, model, optimizer, step=0, epoch=0, config=GCFG,
                           base_model_id="tiny")
    assert manifest["step"] == 0 and manifest["epoch"] == 0
    assert manifest["base_model_id"] == "tiny"
    assert manifest["config"]["num_experts"] == 12
    assert set(manifest["shards"]) == set(EXPERTS)
    for name in EXPERTS:
        assert (ckpt / "shards" / f"{name}.pt").exists()

    loaded_manifest, shard_map = load_shards(ckpt)
    assert loaded_manifest["step"] == 0
    assert set(shard_map) == set(EXPERTS)
    for name in EXPERTS:
        shard = shard_map[name]
        assert shard["expert"] == name
        assert shard["expert_index"] == EXPERTS.index(name)
        saved = expert_weights(model, name)
        for layer, projs in saved.items():
            w = shard["weights"][str(layer)]
            for proj, tensor in projs.items():
                assert torch.equal(w[proj], tensor), (name, layer, proj)
        # No optimizer steps yet: entries stored gracefully as empty dicts.
        assert all(entry == {} for layer in shard["optim"].values()
                   for entry in layer.values())


def test_subset_restore_only_touches_named_expert(tmp_path):
    model = tiny_grafted()
    optimizer = make_optimizer(model)
    ckpt = tmp_path / "ckpt"
    save_shards(ckpt, model, optimizer, step=3, epoch=0, config=GCFG)
    saved_syntax = expert_weights(model, "Syntax")

    scramble_experts(model, offset=0.5)
    modified = {name: expert_weights(model, name) for name in EXPERTS}

    manifest, shard_map = load_shards(ckpt, experts=["Syntax"])
    apply_shards(model, optimizer, shard_map, manifest)

    assert_weights_equal(expert_weights(model, "Syntax"), saved_syntax)
    for name in EXPERTS:
        if name != "Syntax":
            assert_weights_equal(expert_weights(model, name), modified[name])


def test_rollback_expert(tmp_path):
    model = tiny_grafted()
    optimizer = make_optimizer(model)
    ckpt = tmp_path / "ckpt"
    save_shards(ckpt, model, optimizer, step=1, epoch=0, config=GCFG)
    saved_vector = expert_weights(model, "Vector")

    scramble_experts(model, offset=-0.25)
    modified = {name: expert_weights(model, name) for name in EXPERTS}

    rollback_expert(ckpt, model, optimizer, "Vector")

    assert_weights_equal(expert_weights(model, "Vector"), saved_vector)
    for name in EXPERTS:
        if name != "Vector":
            assert_weights_equal(expert_weights(model, name), modified[name])


def test_optimizer_slice_round_trip(tmp_path):
    model = tiny_grafted()
    optimizer = make_optimizer(model)
    two_optimizer_steps(model, optimizer)

    banks = dict(iter_banks(model))
    syntax = banks[0].experts[EXPERTS.index("Syntax")]
    saved_exp_avg = optimizer.state[syntax.gate_proj.weight]["exp_avg"].clone()
    saved_router_row = optimizer.state[banks[0].router.weight]["exp_avg"][2].clone()
    assert saved_exp_avg.abs().sum() > 0

    ckpt = tmp_path / "ckpt"
    save_shards(ckpt, model, optimizer, step=2, epoch=0, config=GCFG)

    optimizer.state.clear()
    assert len(optimizer.state) == 0

    manifest, shard_map = load_shards(ckpt, experts=["Syntax"])
    apply_shards(model, optimizer, shard_map, manifest)

    restored = optimizer.state[syntax.gate_proj.weight]
    assert torch.equal(restored["exp_avg"], saved_exp_avg)
    assert float(restored["step"]) == 2.0
    router_state = optimizer.state[banks[0].router.weight]
    assert torch.equal(router_state["exp_avg"][2], saved_router_row)
    # Other experts' optimizer state was not recreated by the subset restore.
    abacus = banks[0].experts[EXPERTS.index("Abacus")]
    assert abacus.gate_proj.weight not in optimizer.state


def test_sha_mismatch_raises(tmp_path):
    model = tiny_grafted()
    optimizer = make_optimizer(model)
    ckpt = tmp_path / "ckpt"
    save_shards(ckpt, model, optimizer, step=0, epoch=0, config=GCFG)
    shard_file = ckpt / "shards" / "Syntax.pt"
    data = shard_file.read_bytes()
    shard_file.write_bytes(data + b"corruption")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_shards(ckpt)
