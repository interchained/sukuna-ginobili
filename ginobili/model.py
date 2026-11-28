"""Model loader for the Ginobili training stack.

``build_grafted_model`` is the single entry point other lanes should use
to obtain a grafted, frozen-backbone model, whether the source is a
``LlamaConfig`` (random-init, for tests / smoke runs), a Hugging Face
path/name (the real backbone), or an already-built ``nn.Module``.

``base_weights_hash`` fingerprints the frozen (non-bank) weights. The
pack manifest (Lane C, ``ginobili/pack.py``) uses it to identify exactly
which base a pack was trained against: any change to a base weight, its
dtype, or its shape changes the hash, while bank (expert/router) weights
never affect it.
"""
from __future__ import annotations

import hashlib

import torch
import torch.nn as nn

from .config import GinobiliConfig
from .graft import count_parameters, graft_model, iter_banks


def _load_base(source, dtype=None):
    """Materialise the ungrafted backbone from any supported source."""
    # Delayed imports: transformers is heavy and only needed here.
    from transformers import LlamaConfig

    if isinstance(source, LlamaConfig):
        from transformers import LlamaForCausalLM

        model = LlamaForCausalLM(source)
    elif isinstance(source, str):
        from transformers import AutoModelForCausalLM

        kwargs = {}
        if dtype is not None:
            kwargs["dtype"] = dtype
        model = AutoModelForCausalLM.from_pretrained(source, **kwargs)
    elif isinstance(source, nn.Module):
        model = source
    else:
        raise TypeError(
            "source must be a LlamaConfig, a str path/name, or an nn.Module; "
            f"got {type(source).__name__}"
        )
    return model


def build_grafted_model(source, config: GinobiliConfig | None = None,
                        dtype=None, device=None):
    """Build (or accept) a backbone, graft expert banks, verify the freeze.

    Args:
        source: ``LlamaConfig`` | str HF path/name | ``nn.Module``.
        config: ``GinobiliConfig``; defaults to the locked spec.
        dtype: optional ``torch.dtype`` to cast the model to.
        device: optional device to move the model to.

    Returns:
        ``(model, report)`` where ``report`` is ``count_parameters(model)``
        (``total`` / ``trainable`` / ``frozen``) plus:

        - ``hidden_size``: backbone hidden size.
        - ``num_layers``: number of decoder layers.
        - ``num_banks``: total number of grafted ``ExpertBank`` modules
          (one per layer for a fully grafted model).
        - ``banks_per_layer``: list with the bank count of each layer
          (``[1, 1, ...]`` for a fully grafted model).
        - ``num_experts_per_bank`` / ``expert_intermediate``: from config.

    Raises:
        RuntimeError: if any trainable parameter is not a bank parameter,
            or if no bank was grafted at all.
    """
    config = config or GinobiliConfig()
    model = _load_base(source, dtype=dtype)
    if dtype is not None:
        model = model.to(dtype)
    if device is not None:
        model = model.to(device)

    graft_model(model, config)

    base_dtype = next(q.dtype for name, q in model.named_parameters()
                      if ".bank." not in name)
    for _layer_idx, bank in iter_banks(model):
        bank.to(base_dtype)

    # Verify the freeze contract: graft_model is supposed to guarantee it,
    # but the loader is the trust boundary for every other lane, so check.
    offenders = [name for name, p in model.named_parameters()
                 if p.requires_grad and ".bank." not in name]
    if offenders:
        raise RuntimeError(
            "build_grafted_model: trainable parameters outside the expert "
            f"banks after grafting: {offenders[:5]}"
            + (f" (+{len(offenders) - 5} more)" if len(offenders) > 5 else "")
        )

    banks = list(iter_banks(model))
    if not banks:
        raise RuntimeError(
            "build_grafted_model: grafting produced no expert banks; "
            "the source does not look like a Llama-style model"
        )

    core = model.model if hasattr(model, "model") else model
    num_layers = len(core.layers)
    per_layer = [0] * num_layers
    for layer_idx, _bank in banks:
        per_layer[layer_idx] += 1

    report = count_parameters(model)
    report.update({
        "hidden_size": int(model.config.hidden_size),
        "num_layers": int(num_layers),
        "num_banks": len(banks),
        "banks_per_layer": per_layer,
        "num_experts_per_bank": int(config.num_experts),
        "expert_intermediate": int(config.expert_intermediate),
    })
    return model, report


def base_weights_hash(model: nn.Module) -> str:
    """SHA-256 hex over the frozen (non-bank) parameters, in name order.

    Deterministic and dtype-aware: for each parameter whose name does not
    contain ``".bank."``, the hash absorbs the parameter name, its dtype,
    its shape, and its raw bytes (CPU, contiguous). Two models with
    identical base weights hash identically regardless of their expert
    banks; changing any base weight, dtype, or shape changes the hash.
    """
    h = hashlib.sha256()
    frozen = [(name, p) for name, p in model.named_parameters()
              if ".bank." not in name]
    # named_parameters() order is deterministic for a given architecture,
    # but sort by name to make the "name order" contract explicit and
    # independent of module registration order.
    frozen.sort(key=lambda item: item[0])
    for name, p in frozen:
        t = p.detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(b"\x00")
        h.update(str(t.dtype).encode("utf-8"))
        h.update(b"\x00")
        h.update(",".join(str(d) for d in t.shape).encode("utf-8"))
        h.update(b"\x00")
        try:
            raw = t.numpy().tobytes()
        except Exception:
            # e.g. dtypes numpy cannot represent (bfloat16): view as bytes.
            raw = t.view(torch.uint8).numpy().tobytes() if t.dtype != torch.bfloat16 \
                else t.view(torch.int16).numpy().tobytes()
        h.update(raw)
    return h.hexdigest()
