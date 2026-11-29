"""Cryptographic base-model binding: fingerprinting and the
fail-closed pack loader.

Tiny fixtures only: a random 2-layer Llama on CPU and fake base
model directories holding a few small safetensors shards.
"""
import hashlib
import json
import os

import pytest
import torch
from safetensors.torch import save_file
from transformers import LlamaConfig, LlamaForCausalLM

from ginobili import EXPERTS, GinobiliConfig, graft_model
from ginobili.binding import (ALGO_BASE_FILES, ALGO_FROZEN_PARAMS,
                              BaseBindingError, fingerprint_base_dir,
                              verify_pack_binding)
from ginobili.model import base_weights_hash
from ginobili.pack import load_pack, save_pack, save_pack_from_shards

BASE_ID = "tiny-llama-test"


def tiny_grafted(seed=0):
    torch.manual_seed(seed)
    cfg = LlamaConfig(hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, vocab_size=256)
    model = LlamaForCausalLM(cfg)
    graft_model(model, GinobiliConfig(expert_intermediate=32))
    model.eval()
    return model


# ----------------------------------------------------------------
# Fake base model directories (files-algorithm fixtures)

_SHARD_A = "model-00001-of-00002.safetensors"
_SHARD_B = "model-00002-of-00002.safetensors"


def _write_base_dir(root, seed=0, hidden=64, reverse_index=False):
    g = torch.Generator().manual_seed(seed)
    os.makedirs(root)
    cfg = {"architectures": ["LlamaForCausalLM"], "hidden_size": hidden,
           "num_hidden_layers": 2, "vocab_size": 256}
    with open(os.path.join(root, "config.json"), "w") as f:
        json.dump(cfg, f)
    save_file({"model.embed_tokens.weight":
               torch.randn(256, hidden, generator=g)},
              os.path.join(root, _SHARD_A), metadata={"format": "pt"})
    save_file({"model.layers.0.self_attn.q_proj.weight":
               torch.randn(hidden, hidden, generator=g)},
              os.path.join(root, _SHARD_B), metadata={"format": "pt"})
    pairs = [("model.embed_tokens.weight", _SHARD_A),
             ("model.layers.0.self_attn.q_proj.weight", _SHARD_B)]
    if reverse_index:
        pairs.reverse()
    with open(os.path.join(root, "model.safetensors.index.json"),
              "w") as f:
        json.dump({"metadata": {}, "weight_map": dict(pairs)}, f)
    return root


def _flip_one_byte(path):
    with open(path, "r+b") as f:
        data = bytearray(f.read())
        data[-1] ^= 0xFF
        f.seek(0)
        f.write(data)


def test_fingerprint_base_dir_deterministic(tmp_path):
    a = _write_base_dir(str(tmp_path / "a"))
    b = _write_base_dir(str(tmp_path / "b"))
    assert fingerprint_base_dir(a) == fingerprint_base_dir(b)
    assert fingerprint_base_dir(a) == fingerprint_base_dir(a)
    assert len(fingerprint_base_dir(a)) == 64


def test_fingerprint_base_dir_one_byte_change(tmp_path):
    root = _write_base_dir(str(tmp_path / "base"))
    before = fingerprint_base_dir(root)
    _flip_one_byte(os.path.join(root, _SHARD_B))
    assert fingerprint_base_dir(root) != before


def test_fingerprint_base_dir_config_change(tmp_path):
    a = _write_base_dir(str(tmp_path / "a"), hidden=64)
    b = _write_base_dir(str(tmp_path / "b"), hidden=128)
    assert fingerprint_base_dir(a) != fingerprint_base_dir(b)


def test_fingerprint_base_dir_index_order_irrelevant(tmp_path):
    a = _write_base_dir(str(tmp_path / "a"))
    b = _write_base_dir(str(tmp_path / "b"), reverse_index=True)
    assert fingerprint_base_dir(a) == fingerprint_base_dir(b)


def test_fingerprint_base_dir_single_file_no_index(tmp_path):
    root = str(tmp_path / "single")
    os.makedirs(root)
    with open(os.path.join(root, "config.json"), "w") as f:
        json.dump({"hidden_size": 64}, f)
    save_file({"w": torch.zeros(4, 4)},
              os.path.join(root, "model.safetensors"),
              metadata={"format": "pt"})
    fp = fingerprint_base_dir(root)
    assert fp == fingerprint_base_dir(root) and len(fp) == 64


def test_fingerprint_base_dir_unfingerprintable(tmp_path):
    empty = str(tmp_path / "empty")
    os.makedirs(empty)
    with pytest.raises(BaseBindingError):
        fingerprint_base_dir(empty)
    no_shards = str(tmp_path / "no_shards")
    os.makedirs(no_shards)
    with open(os.path.join(no_shards, "config.json"), "w") as f:
        json.dump({}, f)
    with pytest.raises(BaseBindingError):
        fingerprint_base_dir(no_shards)


# ----------------------------------------------------------------
# Fail-closed loading, frozen-params packs

def test_load_pack_verifies_without_caller_assertions(tmp_path):
    src = tiny_grafted()
    manifest = save_pack(src, str(tmp_path / "pack"), BASE_ID)
    assert manifest["base_fingerprint"] == base_weights_hash(src)
    assert manifest["base_fingerprint_algorithm"] == ALGO_FROZEN_PARAMS
    # No expected id/hash passed: the loader still verifies, against
    # the destination model's own frozen weights.
    out = load_pack(tiny_grafted(), str(tmp_path / "pack"))
    assert out["base_fingerprint"] == manifest["base_fingerprint"]


def test_load_pack_mismatched_base_refused(tmp_path):
    src = tiny_grafted(seed=0)
    save_pack(src, str(tmp_path / "pack"), BASE_ID)
    other_base = tiny_grafted(seed=1)  # same arch, different weights
    assert base_weights_hash(other_base) != base_weights_hash(src)
    with pytest.raises(BaseBindingError):
        load_pack(other_base, str(tmp_path / "pack"))


def test_load_pack_missing_fingerprint_refused(tmp_path):
    src = tiny_grafted()
    pack_dir = str(tmp_path / "pack")
    save_pack(src, pack_dir, BASE_ID)
    manifest_path = os.path.join(pack_dir, "pack.json")
    with open(manifest_path) as f:
        manifest = json.load(f)
    del manifest["base_fingerprint"]
    del manifest["base_weights_hash"]
    with open(manifest_path, "w") as f:
        json.dump(manifest, f)
    with pytest.raises(BaseBindingError):
        load_pack(tiny_grafted(), pack_dir)


def test_save_pack_assertion_must_match_measured_fingerprint(tmp_path):
    src = tiny_grafted()
    with pytest.raises(BaseBindingError):
        save_pack(src, str(tmp_path / "pack"), BASE_ID,
                  base_weights_hash="0" * 64)
    manifest = save_pack(src, str(tmp_path / "pack2"), BASE_ID,
                         base_weights_hash=base_weights_hash(src))
    assert manifest["base_fingerprint"] == base_weights_hash(src)


def test_verify_pack_binding_unknown_algorithm_refused():
    manifest = {"base_fingerprint": "ab" * 32,
                "base_fingerprint_algorithm": "md5-ish"}
    with pytest.raises(BaseBindingError):
        verify_pack_binding(manifest, model=tiny_grafted())


# ----------------------------------------------------------------
# Base-files-bound packs

def test_files_bound_pack_lifecycle(tmp_path):
    base_dir = _write_base_dir(str(tmp_path / "base"))
    src = tiny_grafted()
    pack_dir = str(tmp_path / "pack")
    manifest = save_pack(src, pack_dir, BASE_ID, base_dir=base_dir)
    assert manifest["base_fingerprint_algorithm"] == ALGO_BASE_FILES
    assert manifest["base_fingerprint"] == fingerprint_base_dir(base_dir)

    # Verifiable only with the base directory in hand.
    load_pack(tiny_grafted(), pack_dir, base_dir=base_dir)
    with pytest.raises(BaseBindingError):
        load_pack(tiny_grafted(), pack_dir)

    tampered = _write_base_dir(str(tmp_path / "tampered"))
    _flip_one_byte(os.path.join(tampered, _SHARD_A))
    with pytest.raises(BaseBindingError):
        load_pack(tiny_grafted(), pack_dir, base_dir=tampered)


# ----------------------------------------------------------------
# Shard assembly binding

def _write_shards(model, run_dir, base_hash):
    """Fabricate a shard dir in the documented format (mirrors the
    helper in test_ginobili_pack.py), optionally recording the run's
    base_weights_hash in the run manifest."""
    shards_dir = os.path.join(run_dir, "shards")
    os.makedirs(shards_dir)
    entries = {}
    banks = {i: layer.mlp.bank
             for i, layer in enumerate(model.model.layers)}
    for name in EXPERTS:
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
        torch.save({"expert": name, "expert_index": e,
                    "weights": weights}, path)
        with open(path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        entries[name] = {"file": f"shards/{name}.pt", "sha256": digest}
    cfg = {"num_experts": 12, "top_k": 6, "expert_intermediate": 32,
           "full_court_k": 12, "widen_threshold": 0.55,
           "supervision_boost": 0.35, "load_balance_weight": 0.01}
    run = {"format_version": 1, "step": 42, "epoch": 1,
           "config": cfg, "shards": entries}
    if base_hash is not None:
        run["base_weights_hash"] = base_hash
    with open(os.path.join(run_dir, "run_manifest.json"), "w") as f:
        json.dump(run, f)


def test_shards_pack_binds_from_run_manifest(tmp_path):
    src = tiny_grafted()
    run_dir = str(tmp_path / "run")
    _write_shards(src, run_dir, base_weights_hash(src))
    # No hash argument, no base_dir: the run manifest's recorded
    # fingerprint is the binding source.
    manifest = save_pack_from_shards(run_dir, str(tmp_path / "pack"),
                                     BASE_ID)
    assert manifest["base_fingerprint"] == base_weights_hash(src)
    assert manifest["base_fingerprint_algorithm"] == ALGO_FROZEN_PARAMS
    load_pack(tiny_grafted(), str(tmp_path / "pack"))


def test_shards_pack_without_any_binding_refused(tmp_path):
    src = tiny_grafted()
    run_dir = str(tmp_path / "run")
    _write_shards(src, run_dir, None)
    with pytest.raises(BaseBindingError):
        save_pack_from_shards(run_dir, str(tmp_path / "pack"), BASE_ID)
