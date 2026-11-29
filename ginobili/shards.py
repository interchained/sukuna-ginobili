"""Per-expert checkpoint shards for Ginobili training runs.

Layout (a format contract, also consumed by the pack/export lane):

    <ckpt_dir>/run_manifest.json
    <ckpt_dir>/shards/<ExpertName>.pt        (torch.save)

Each shard file holds one expert's slice of every grafted layer:

    {"format_version": 1,
     "expert": <name>, "expert_index": <int>,
     "weights": {str(layer): {"gate_proj": W, "up_proj": W, "down_proj": W,
                              "router_row": W[hidden]}},
     "optim":   {str(layer): {"gate_proj": {"step": float, "exp_avg": T,
                                            "exp_avg_sq": T},
                              "up_proj": {...}, "down_proj": {...},
                              "router_row": {"step": float, "exp_avg": row,
                                             "exp_avg_sq": row}}}}

The router is a single Linear per layer shared by all 12 experts, so each
expert's shard carries only its own row of the router weight and the
matching row slices of the router's AdamW state.

run_manifest.json:

    {"format_version": 1, "step": int, "epoch": int,
     "base_model_id": str | None,
     "base_weights_hash": <sha256-frozen-params-v1 fingerprint of the
                           base the run trains against, measured at
                           checkpoint time; the pack binding source>,
     "config": {GinobiliConfig fields},
     "scheduler": <scheduler state_dict if JSON-safe, else
                   {"lr": float, "last_epoch": int}, else None>,
     "shards": {expert_name: {"file": "shards/<ExpertName>.pt",
                              "sha256": <hex of file bytes>}}}

Restores are subset-safe: applying a shard touches only that expert's
weights and optimizer slices (for the shared router, only that expert's
row of the state tensors is written; other rows are preserved).
"""
import hashlib
import io
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path

import torch

from .data import EXPERTS
from .graft import iter_banks
from .model import base_weights_hash

FORMAT_VERSION = 1
_PROJ_NAMES = ("gate_proj", "up_proj", "down_proj")


def _expert_name(index: int) -> str:
    return EXPERTS[index] if index < len(EXPERTS) else f"Expert{index}"


def _step_float(state: dict) -> float:
    step = state.get("step", 0.0)
    if torch.is_tensor(step):
        return float(step.item())
    return float(step)


def _opt_entry(optimizer, param) -> dict:
    """AdamW state slice for one parameter ({} if the param has no state)."""
    if optimizer is None:
        return {}
    state = optimizer.state.get(param)
    if not state or "exp_avg" not in state:
        return {}
    return {
        "step": _step_float(state),
        "exp_avg": state["exp_avg"].detach().cpu().clone(),
        "exp_avg_sq": state["exp_avg_sq"].detach().cpu().clone(),
    }


def _router_opt_entry(optimizer, router_weight, expert_index: int) -> dict:
    """Row slice of the shared router's AdamW state for one expert."""
    if optimizer is None:
        return {}
    state = optimizer.state.get(router_weight)
    if not state or "exp_avg" not in state:
        return {}
    return {
        "step": _step_float(state),
        "exp_avg": state["exp_avg"][expert_index].detach().cpu().clone(),
        "exp_avg_sq": state["exp_avg_sq"][expert_index].detach().cpu().clone(),
    }


def _scheduler_manifest(scheduler) -> dict | None:
    if scheduler is None:
        return None
    try:
        state = scheduler.state_dict()
        json.dumps(state)  # only keep it if it survives JSON round-trip
        return state
    except (TypeError, ValueError, AttributeError):
        pass
    try:
        return {"lr": float(scheduler.get_last_lr()[0]),
                "last_epoch": int(scheduler.last_epoch)}
    except Exception:
        return None


def save_shards(ckpt_dir, model, optimizer, step, epoch, config,
                base_model_id=None, scheduler=None) -> dict:
    """Write per-expert shards + run_manifest.json under `ckpt_dir`.

    Returns the manifest dict. Optimizer entries are stored as empty
    dicts for parameters that have no state yet (e.g. step 0).
    """
    ckpt_dir = Path(ckpt_dir)
    shards_dir = ckpt_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    banks = dict(iter_banks(model))
    num_experts = config.num_experts if config is not None else len(EXPERTS)

    shard_infos = {}
    for index in range(num_experts):
        name = _expert_name(index)
        weights, optim = {}, {}
        for layer, bank in banks.items():
            expert = bank.experts[index]
            weights[str(layer)] = {
                "gate_proj": expert.gate_proj.weight.detach().cpu().clone(),
                "up_proj": expert.up_proj.weight.detach().cpu().clone(),
                "down_proj": expert.down_proj.weight.detach().cpu().clone(),
                "router_row": bank.router.weight[index].detach().cpu().clone(),
            }
            optim[str(layer)] = {
                "gate_proj": _opt_entry(optimizer, expert.gate_proj.weight),
                "up_proj": _opt_entry(optimizer, expert.up_proj.weight),
                "down_proj": _opt_entry(optimizer, expert.down_proj.weight),
                "router_row": _router_opt_entry(optimizer, bank.router.weight, index),
            }
        shard = {"format_version": FORMAT_VERSION, "expert": name,
                 "expert_index": index, "weights": weights, "optim": optim}
        path = shards_dir / f"{name}.pt"
        torch.save(shard, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        shard_infos[name] = {"file": f"shards/{name}.pt", "sha256": digest}

    if config is None:
        config_dict = {}
    elif is_dataclass(config):
        config_dict = asdict(config)
    else:
        config_dict = dict(config)
    manifest = {
        "format_version": FORMAT_VERSION,
        "step": int(step),
        "epoch": int(epoch),
        "base_model_id": base_model_id,
        # The base binding, measured from the live model at training
        # time: save_pack_from_shards stamps it into any pack
        # assembled from these shards, and load_pack verifies it
        # fail-closed (see ginobili.binding).
        "base_weights_hash": base_weights_hash(model),
        "config": config_dict,
        "scheduler": _scheduler_manifest(scheduler),
        "shards": shard_infos,
    }
    (ckpt_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def _torch_load_bytes(data: bytes):
    try:
        return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    except TypeError:  # older torch without weights_only
        return torch.load(io.BytesIO(data), map_location="cpu")


def load_shards(ckpt_dir, experts=None):
    """Load (manifest, {expert_name: shard}) verifying each shard's sha256.

    `experts=None` loads every shard listed in the manifest. Raises
    ValueError on a sha256 mismatch.
    """
    ckpt_dir = Path(ckpt_dir)
    manifest = json.loads((ckpt_dir / "run_manifest.json").read_text())
    names = list(manifest["shards"].keys()) if experts is None else list(experts)
    shard_map = {}
    for name in names:
        info = manifest["shards"][name]
        data = (ckpt_dir / info["file"]).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != info["sha256"]:
            raise ValueError(
                f"sha256 mismatch for shard {name!r}: manifest {info['sha256']}, "
                f"file {digest}")
        shard_map[name] = _torch_load_bytes(data)
    return manifest, shard_map


def _restore_param_state(optimizer, param, entry) -> None:
    if optimizer is None or not entry:
        return
    state = optimizer.state[param]
    if "exp_avg" in entry:
        state["exp_avg"] = entry["exp_avg"].detach().clone().to(
            device=param.device, dtype=param.dtype)
    if "exp_avg_sq" in entry:
        state["exp_avg_sq"] = entry["exp_avg_sq"].detach().clone().to(
            device=param.device, dtype=param.dtype)
    if "step" in entry:
        state["step"] = torch.tensor(float(entry["step"]), device=param.device)


def _restore_router_row_state(optimizer, router_weight, entry, expert_index) -> None:
    """Merge one expert's row into the shared router's optimizer state."""
    if optimizer is None or not entry:
        return
    state = optimizer.state[router_weight]
    if state.get("exp_avg") is None or state["exp_avg"].shape != router_weight.shape:
        state["exp_avg"] = torch.zeros_like(router_weight)
        state["exp_avg_sq"] = torch.zeros_like(router_weight)
    if "exp_avg" in entry:
        with torch.no_grad():
            state["exp_avg"][expert_index].copy_(
                entry["exp_avg"].to(device=router_weight.device,
                                    dtype=router_weight.dtype))
    if "exp_avg_sq" in entry:
        with torch.no_grad():
            state["exp_avg_sq"][expert_index].copy_(
                entry["exp_avg_sq"].to(device=router_weight.device,
                                       dtype=router_weight.dtype))
    if "step" in entry:
        state["step"] = torch.tensor(float(entry["step"]),
                                      device=router_weight.device)


def apply_shards(model, optimizer, shard_map, manifest) -> None:
    """Restore weights + optimizer state for exactly the experts in shard_map.

    No other expert's weights or optimizer state is modified. For the
    shared per-layer router, only the restored experts' rows are written.
    `manifest` is accepted for contract symmetry (callers pass the dict
    returned by load_shards); the shard dicts carry everything needed.
    """
    banks = dict(iter_banks(model))
    for name, shard in shard_map.items():
        index = int(shard["expert_index"])
        weights = shard.get("weights", {})
        optim = shard.get("optim", {})
        for layer_str, layer_weights in weights.items():
            bank = banks[int(layer_str)]
            expert = bank.experts[index]
            with torch.no_grad():
                for proj in _PROJ_NAMES:
                    param = getattr(expert, proj).weight
                    param.copy_(layer_weights[proj].to(device=param.device,
                                                       dtype=param.dtype))
                router_weight = bank.router.weight
                router_weight[index].copy_(
                    layer_weights["router_row"].to(device=router_weight.device,
                                                   dtype=router_weight.dtype))
            layer_optim = optim.get(layer_str, {})
            for proj in _PROJ_NAMES:
                _restore_param_state(optimizer, getattr(expert, proj).weight,
                                     layer_optim.get(proj, {}))
            _restore_router_row_state(optimizer, bank.router.weight,
                                      layer_optim.get("router_row", {}), index)


def rollback_expert(ckpt_dir, model, optimizer, expert_name):
    """Load one expert's shard from `ckpt_dir` and apply only it."""
    manifest, shard_map = load_shards(ckpt_dir, experts=[expert_name])
    apply_shards(model, optimizer, shard_map, manifest)
    return manifest
