"""Expert packs: the portable Ginobili expert artifact.

A pack is a directory holding ONLY the trained expert-bank tensors of a
grafted model (routers + micro experts for every layer), bound to one
specific frozen base model. See docs/PACK_FORMAT.md for the full
contract.

Pack layout:
    pack.json          manifest (see save_pack)
    pack.safetensors   tensors, keys:
        "layers.{L}.bank.router.weight"
            [n_present, hidden] — router rows for the included experts
            only, in canonical EXPERTS order.
        "layers.{L}.bank.experts.{E}.{gate_proj,up_proj,down_proj}.weight"
            E is the expert's canonical index (0..num_experts-1); only
            included experts appear.

Loading a pack into a grafted model whose arch matches the manifest
copies the tensors into the banks and marks every expert NOT in the
pack as absent (see ExpertBank.absent), so a subset pack runs with its
missing experts truly removed from routing.
"""
import hashlib
import json
import os
from dataclasses import asdict

import torch
from safetensors.torch import load_file, save_file

from .config import GinobiliConfig
from .data import EXPERTS, EXPERT_INDEX
from .graft import iter_banks

PACK_FORMAT_VERSION = 1
PACK_JSON = "pack.json"
PACK_TENSORS = "pack.safetensors"
_PROJS = ("gate_proj", "up_proj", "down_proj")


def _resolve_experts(experts):
    """Return (names, indices) in canonical EXPERTS order."""
    if experts is None:
        names = list(EXPERTS)
    else:
        names = list(experts)
        unknown = [n for n in names if n not in EXPERT_INDEX]
        if unknown:
            raise ValueError(f"unknown experts: {unknown}")
        names = sorted(set(names), key=EXPERT_INDEX.__getitem__)
    return names, [EXPERT_INDEX[n] for n in names]


def mask_absent_experts(model, present_expert_names) -> None:
    """Set absent masking on every bank: experts not in
    `present_expert_names` are masked out of routing (see
    ExpertBank.absent). Present experts are exactly the complement."""
    present = {EXPERT_INDEX[n] for n in present_expert_names}
    absent = frozenset(i for i in range(len(EXPERTS)) if i not in present)
    for _, bank in iter_banks(model):
        bank.absent = absent


def _arch_of(banks):
    layer0 = banks[0][1]
    return {
        "num_layers": len(banks),
        "hidden_size": int(layer0.router.weight.shape[1]),
        "expert_intermediate": int(layer0.experts[0].gate_proj.weight.shape[0]),
    }


def _write_pack(out_dir, tensors, manifest):
    os.makedirs(out_dir, exist_ok=True)
    manifest = dict(manifest)
    manifest["format_version"] = PACK_FORMAT_VERSION
    manifest["created_by"] = "sukuna-ginobili"
    save_file(tensors, os.path.join(out_dir, PACK_TENSORS),
              metadata={"format": "pt"})
    with open(os.path.join(out_dir, PACK_JSON), "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    return manifest


def save_pack(model, out_dir, base_model_id, base_weights_hash, experts=None):
    """Extract only the bank/router tensors of a grafted model into a pack.

    experts=None means all experts; a subset writes only those experts'
    tensors and only their router rows.
    """
    names, indices = _resolve_experts(experts)
    banks = list(iter_banks(model))
    if not banks:
        raise ValueError("model has no grafted expert banks")
    tensors = {}
    for layer_idx, bank in banks:
        router = bank.router.weight.detach().cpu()
        tensors[f"layers.{layer_idx}.bank.router.weight"] = \
            router[indices].contiguous()
        for e in indices:
            expert = bank.experts[e]
            for proj in _PROJS:
                tensors[f"layers.{layer_idx}.bank.experts.{e}.{proj}.weight"] = \
                    getattr(expert, proj).weight.detach().cpu().contiguous()
    cfg = banks[0][1].config
    manifest = {
        "base_model_id": base_model_id,
        "base_weights_hash": base_weights_hash,
        "arch": _arch_of(banks),
        "config": asdict(cfg),
        "experts": names,
        "expert_indices": indices,
    }
    return _write_pack(out_dir, tensors, manifest)


def save_pack_from_shards(shards_dir, out_dir, base_model_id,
                          base_weights_hash, experts=None):
    """Assemble a pack from a per-expert checkpoint shard directory,
    without a live model. See docs/PACK_FORMAT.md for the shard format.

    Default experts = all shards present in run_manifest.json.
    """
    with open(os.path.join(shards_dir, "run_manifest.json")) as f:
        run = json.load(f)
    if run.get("format_version") != 1:
        raise ValueError(f"unsupported shard format_version: "
                         f"{run.get('format_version')}")
    shard_entries = run["shards"]
    if experts is None:
        experts = list(shard_entries)
    names, indices = _resolve_experts(experts)
    missing = [n for n in names if n not in shard_entries]
    if missing:
        raise ValueError(f"requested experts have no shard: {missing}")

    loaded = {}
    num_layers = None
    for name in names:
        entry = shard_entries[name]
        path = os.path.join(shards_dir, entry["file"])
        with open(path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        if "sha256" in entry and entry["sha256"] != digest:
            raise ValueError(f"shard sha256 mismatch for {name}")
        shard = torch.load(path, map_location="cpu", weights_only=True)
        if shard["expert"] != name or int(shard["expert_index"]) != EXPERT_INDEX[name]:
            raise ValueError(f"shard identity mismatch: {path}")
        layers = sorted(int(k) for k in shard["weights"])
        if num_layers is None:
            num_layers = len(layers)
        elif len(layers) != num_layers:
            raise ValueError(f"shard {name} has {len(layers)} layers, "
                             f"expected {num_layers}")
        loaded[name] = shard["weights"]

    tensors = {}
    router_rows = {}  # layer -> {expert_index: row}
    hidden = expert_inter = None
    for layer in range(num_layers):
        rows = []
        for name, e in zip(names, indices):
            w = loaded[name][str(layer)]
            for proj in _PROJS:
                tensors[f"layers.{layer}.bank.experts.{e}.{proj}.weight"] = \
                    w[proj].detach().cpu().contiguous()
            rows.append(w["router_row"].detach().cpu().reshape(1, -1))
            if hidden is None:
                hidden = int(w["gate_proj"].shape[1])
                expert_inter = int(w["gate_proj"].shape[0])
        tensors[f"layers.{layer}.bank.router.weight"] = \
            torch.cat(rows, dim=0).contiguous()

    cfg_dict = dict(run["config"])
    manifest = {
        "base_model_id": base_model_id,
        "base_weights_hash": base_weights_hash,
        "arch": {"num_layers": num_layers, "hidden_size": hidden,
                 "expert_intermediate": expert_inter},
        "config": cfg_dict,
        "experts": names,
        "expert_indices": indices,
        "source": {"step": run.get("step"), "epoch": run.get("epoch")},
    }
    return _write_pack(out_dir, tensors, manifest)


def load_pack(model, pack_dir, base_model_id=None, base_weights_hash=None):
    """Load a pack into a grafted model.

    Refuses (ValueError) when the manifest's base binding does not match
    the expected base_model_id / base_weights_hash given here. Copies
    the pack tensors into the model's banks (router rows land in the
    rows of the pack's experts) and sets absent masking for every expert
    not in the pack. Returns the manifest.
    """
    with open(os.path.join(pack_dir, PACK_JSON)) as f:
        manifest = json.load(f)
    if manifest.get("format_version") != PACK_FORMAT_VERSION:
        raise ValueError(f"unsupported pack format_version: "
                         f"{manifest.get('format_version')}")
    if base_weights_hash is not None and \
            manifest["base_weights_hash"] != base_weights_hash:
        raise ValueError(
            f"pack is bound to base weights hash "
            f"{manifest['base_weights_hash']}, expected {base_weights_hash}")
    if base_model_id is not None and manifest["base_model_id"] != base_model_id:
        raise ValueError(
            f"pack is bound to base model {manifest['base_model_id']}, "
            f"expected {base_model_id}")

    banks = list(iter_banks(model))
    arch = manifest["arch"]
    if len(banks) != arch["num_layers"]:
        raise ValueError(f"pack has {arch['num_layers']} layers, model has "
                         f"{len(banks)}")
    tensors = load_file(os.path.join(pack_dir, PACK_TENSORS))
    indices = manifest["expert_indices"]
    with torch.no_grad():
        for layer_idx, bank in banks:
            if int(bank.router.weight.shape[1]) != arch["hidden_size"]:
                raise ValueError("hidden_size mismatch between pack and model")
            router = tensors[f"layers.{layer_idx}.bank.router.weight"]
            for row, e in enumerate(indices):
                bank.router.weight[e].copy_(router[row])
                expert = bank.experts[e]
                for proj in _PROJS:
                    key = f"layers.{layer_idx}.bank.experts.{e}.{proj}.weight"
                    getattr(expert, proj).weight.copy_(tensors[key])
    mask_absent_experts(model, manifest["experts"])
    return manifest
