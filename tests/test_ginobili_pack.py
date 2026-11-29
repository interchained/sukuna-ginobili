"""Expert pack round-trip, subset/absent semantics, shard assembly,
base binding, masking, and GGUF export.

Tiny random Llama on CPU, deterministic seeds.
"""
import hashlib
import importlib.util
import json
import os
import sys

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from ginobili import EXPERTS, GinobiliConfig, graft_model
from ginobili.model import base_weights_hash
from ginobili.pack import (load_pack, mask_absent_experts, save_pack,
                           save_pack_from_shards)

BASE_ID = "tiny-llama-test"
SUBSET = ["Syntax", "Operator", "Sentinel"]  # canonical indices 2, 9, 11


def tiny_grafted(seed=0, perturb=True, perturb_seed=1234):
    torch.manual_seed(seed)
    cfg = LlamaConfig(hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, vocab_size=256)
    model = LlamaForCausalLM(cfg)
    graft_model(model, GinobiliConfig(expert_intermediate=32))
    if perturb:
        # Experts are zero-init at graft time; give them real weights so
        # routing actually moves the outputs.
        g = torch.Generator().manual_seed(perturb_seed)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if ".bank." in name:
                    p.copy_(torch.randn(p.shape, generator=g) * 0.2)
    model.eval()
    return model


def fresh_dst():
    """A grafted model with the SAME base weights as tiny_grafted()
    (seed 0) but scrambled banks, so only the pack load can fix it."""
    return tiny_grafted(seed=0, perturb_seed=777)


def logits(model, ids):
    with torch.no_grad():
        return model(ids).logits


@pytest.fixture()
def ids():
    g = torch.Generator().manual_seed(7)
    return torch.randint(0, 256, (2, 12), generator=g)


def test_pack_round_trip_full(tmp_path, ids):
    src = tiny_grafted()
    manifest = save_pack(src, str(tmp_path / "pack"), BASE_ID)
    # The binding is computed at assembly from the model itself.
    assert manifest["base_fingerprint"] == base_weights_hash(src)
    assert manifest["base_fingerprint_algorithm"] == \
        "sha256-frozen-params-v1"
    assert manifest["experts"] == EXPERTS
    assert manifest["expert_indices"] == list(range(12))
    assert manifest["arch"] == {"num_layers": 2, "hidden_size": 64,
                                "expert_intermediate": 32}
    dst = fresh_dst()
    out = load_pack(dst, str(tmp_path / "pack"), base_model_id=BASE_ID,
                    base_weights_hash=manifest["base_fingerprint"])
    assert out["base_weights_hash"] == manifest["base_fingerprint"]
    assert torch.allclose(logits(src, ids), logits(dst, ids), atol=1e-6)


def test_pack_round_trip_subset_and_absent_is_inert(tmp_path, ids):
    src = tiny_grafted()
    save_pack(src, str(tmp_path / "pack"), BASE_ID, experts=SUBSET)
    # Reference: the source model with the same subset masking applied.
    mask_absent_experts(src, SUBSET)
    reference = logits(src, ids)

    dst = fresh_dst()
    manifest = load_pack(dst, str(tmp_path / "pack"))
    assert manifest["experts"] == SUBSET
    assert manifest["expert_indices"] == [2, 9, 11]
    got = logits(dst, ids)
    assert torch.allclose(reference, got, atol=1e-6)

    # Experts outside the subset have zero effect: scramble their
    # weights in the loaded model and the outputs must not move.
    with torch.no_grad():
        for layer in dst.model.layers:
            for e, expert in enumerate(layer.mlp.bank.experts):
                if e not in (2, 9, 11):
                    for p in expert.parameters():
                        p.copy_(torch.randn_like(p) * 5.0)
    assert torch.allclose(reference, logits(dst, ids), atol=1e-6)


def test_base_mismatch_refused(tmp_path):
    src = tiny_grafted()
    save_pack(src, str(tmp_path / "pack"), BASE_ID)
    dst = fresh_dst()
    with pytest.raises(ValueError):
        load_pack(dst, str(tmp_path / "pack"), base_weights_hash="0" * 64)
    with pytest.raises(ValueError):
        load_pack(dst, str(tmp_path / "pack"), base_model_id="other-base")


def _write_shards(model, run_dir, names):
    """Fabricate a shard dir in the documented format from a model."""
    shards_dir = os.path.join(run_dir, "shards")
    os.makedirs(shards_dir)
    entries = {}
    banks = {}
    for i, layer in enumerate(model.model.layers):
        banks[i] = layer.mlp.bank
    for name in names:
        e = EXPERTS.index(name)
        weights = {}
        for i, bank in banks.items():
            expert = bank.experts[e]
            weights[str(i)] = {
                "gate_proj": expert.gate_proj.weight.detach().clone(),
                "up_proj": expert.up_proj.weight.detach().clone(),
                "down_proj": expert.down_proj.weight.detach().clone(),
                "router_row": bank.router.weight.detach()[e].clone(),
            }
        path = os.path.join(shards_dir, f"{name}.pt")
        torch.save({"expert": name, "expert_index": e, "weights": weights},
                   path)
        with open(path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        entries[name] = {"file": f"shards/{name}.pt", "sha256": digest}
    cfg = {"num_experts": 12, "top_k": 6, "expert_intermediate": 32,
           "full_court_k": 12, "widen_threshold": 0.55,
           "supervision_boost": 0.35, "load_balance_weight": 0.01}
    with open(os.path.join(run_dir, "run_manifest.json"), "w") as f:
        json.dump({"format_version": 1, "step": 42, "epoch": 1,
                   "config": cfg, "shards": entries}, f)


def test_save_pack_from_shards_subset(tmp_path, ids):
    src = tiny_grafted()
    run_dir = str(tmp_path / "run")
    _write_shards(src, run_dir, EXPERTS)
    real_hash = base_weights_hash(src)
    manifest = save_pack_from_shards(run_dir, str(tmp_path / "pack"),
                                     BASE_ID, real_hash, experts=SUBSET)
    assert manifest["experts"] == SUBSET
    assert manifest["source"] == {"step": 42, "epoch": 1}
    assert manifest["base_fingerprint"] == real_hash

    mask_absent_experts(src, SUBSET)
    reference = logits(src, ids)
    dst = fresh_dst()
    load_pack(dst, str(tmp_path / "pack"), base_weights_hash=real_hash)
    assert torch.allclose(reference, logits(dst, ids), atol=1e-6)

    with pytest.raises(ValueError):
        save_pack_from_shards(run_dir, str(tmp_path / "pack2"), BASE_ID,
                              real_hash, experts=["Syntax", "Nope"])


def _load_export_script():
    path = os.path.join(os.path.dirname(__file__), "..", "scripts",
                        "export_pack_gguf.py")
    spec = importlib.util.spec_from_file_location("export_pack_gguf", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _gguf():
    try:
        import gguf
        return gguf
    except ImportError:
        sys.path.insert(0, os.environ.get(
            "GGUF_PY_PATH",
            os.path.expanduser("~/workspace/llama.cpp/gguf-py")))
        import gguf
        return gguf


def test_gguf_export(tmp_path):
    gguf = _gguf()
    src = tiny_grafted()
    pack_dir = str(tmp_path / "pack")
    manifest = save_pack(src, pack_dir, BASE_ID, experts=SUBSET)
    out = str(tmp_path / "pack.gguf")
    _load_export_script().export_pack_gguf(pack_dir, out)

    reader = gguf.GGUFReader(out)
    tensors = {t.name: t for t in reader.tensors}
    # GGUF shapes are ggml-ordered (reversed vs torch).
    for layer in range(2):
        assert list(tensors[f"blk.{layer}.ffn_gate_inp.weight"].shape) == [64, 3]
        # Converter layout (PR #4): slices stacked untransposed, so
        # gate/up read [hidden, expert_inter, n_present] in ggml order
        # and down reads [expert_inter, hidden, n_present]. The old
        # expectations below described the transposed run-1 layout the
        # loader refused; this test was not updated when PR #4 landed.
        assert list(tensors[f"blk.{layer}.ffn_gate_exps.weight"].shape) == [64, 32, 3]
        assert list(tensors[f"blk.{layer}.ffn_up_exps.weight"].shape) == [64, 32, 3]
        assert list(tensors[f"blk.{layer}.ffn_down_exps.weight"].shape) == [32, 64, 3]

    def kv(key):
        return reader.get_field(key).contents()

    assert kv("general.architecture") == "ginobili"
    assert kv("ginobili.expert_count") == 12
    assert kv("ginobili.expert_used_count") == 6
    assert kv("ginobili.expert_feed_forward_length") == 32
    assert kv("ginobili.full_court") is False
    assert kv("ginobili.pack.format_version") == 1
    assert kv("ginobili.pack.base_model_id") == BASE_ID
    assert kv("ginobili.pack.base_fingerprint") == \
        manifest["base_fingerprint"]
    assert kv("ginobili.pack.base_fingerprint_algorithm") == \
        "sha256-frozen-params-v1"
    assert kv("ginobili.pack.expert_indices") == [2, 9, 11]
    assert kv("llama.block_count") == 2
    assert kv("llama.embedding_length") == 64


def test_masking_empty_absent_bit_identical():
    model = tiny_grafted()
    bank = model.model.layers[0].mlp.bank
    assert bank.absent == frozenset()
    assert "absent" not in bank.state_dict()
    z = torch.randn(3, 5, 64, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        out, routing = bank(z)
        # Manual reference of the pre-change behavior, computed inline.
        probs = torch.softmax(bank.router(z), dim=-1)
        ks = bank._effective_k(probs, 6, False)
        max_k = int(ks.max())
        vals, idx = probs.topk(max_k, dim=-1)
        ref = torch.zeros_like(z)
        flat_z, flat_ref = z.reshape(-1, 64), ref.reshape(-1, 64)
        flat_idx, flat_vals, flat_k = (idx.reshape(-1, max_k),
                                       vals.reshape(-1, max_k),
                                       ks.reshape(-1))
        for e, expert in enumerate(bank.experts):
            mask = (flat_idx == e) & (
                torch.arange(max_k).unsqueeze(0) < flat_k.unsqueeze(1))
            rows, cols = mask.nonzero(as_tuple=True)
            if rows.numel():
                flat_ref.index_add_(
                    0, rows, expert(flat_z[rows])
                    * flat_vals[rows, cols].unsqueeze(-1))
    assert torch.equal(out, ref)
    assert torch.equal(routing["probs"], probs)


def test_masking_one_absent_renormalizes():
    model = tiny_grafted()
    bank = model.model.layers[0].mlp.bank
    z = torch.randn(3, 5, 64, generator=torch.Generator().manual_seed(3))
    bank.absent = frozenset({0})
    with torch.no_grad():
        out, routing = bank(z)
    probs = routing["probs"]
    assert torch.all(probs[..., 0] == 0)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(3, 5), atol=1e-6)
    # The absent expert's contribution is exactly zero: replacing its
    # weights cannot change the output.
    with torch.no_grad():
        for p in bank.experts[0].parameters():
            p.copy_(torch.randn_like(p) * 10.0)
        out2, _ = bank(z)
    assert torch.equal(out, out2)
    # k is capped at the number of present experts.
    assert int(routing["k"].max()) <= 11
