"""Sukuna-Ginobili: grafted micro-expert MoE on a frozen Llama backbone.

Ginobili v1 (architecture lock, 2026-11-26):
- Frozen Llama-3.1-8B-Instruct backbone.
- 12 micro experts per layer (384 modules), compact SwiGLU, intermediate 512.
- Additive expert branch in parallel with the frozen FFN.
- Learned router, top-k per token (k configurable, default 6).
- Expert output (down) projections zero-initialized: the grafted model is
  exactly the stock backbone before training.
"""
from .config import GinobiliConfig
from .experts import MicroExpert, ExpertBank, routing_supervision_loss, load_balance_loss
from .graft import GraftedMLP, graft_model, count_parameters, iter_banks, set_top_k
from .data import EXPERTS, load_corpus, GinobiliDataset, collate, tokenize_fn_for
from .train import train_steps, expert_weight_movement
from .model import build_grafted_model, base_weights_hash
from .gates import (STATUS_FAIL, STATUS_INVALID, STATUS_PASS,
                    gate0_identity, gate1_awakening, gate2_ablation,
                    gate3_collaboration, gate4_context, gate5_generation,
                    heldout_tripwire, summarize_verdicts)
from .shards import save_shards, load_shards, apply_shards, rollback_expert
from .run import TrainConfig, run_training
from .pack import (PACK_FORMAT_VERSION, save_pack, save_pack_from_shards,
                   load_pack, mask_absent_experts)
from .binding import (ALGO_BASE_FILES, ALGO_FROZEN_PARAMS,
                      BaseBindingError, fingerprint_base_dir)
from .parity import (TOLERANCE_PRESETS, compare_dumps, compare_three,
                     dump_from_model, load_dump, make_dump, save_dump)

__all__ = [
    "GinobiliConfig",
    "MicroExpert",
    "ExpertBank",
    "routing_supervision_loss",
    "load_balance_loss",
    "GraftedMLP",
    "graft_model",
    "count_parameters",
    "iter_banks",
    "set_top_k",
    "EXPERTS",
    "load_corpus",
    "GinobiliDataset",
    "tokenize_fn_for",
    "collate",
    "train_steps",
    "expert_weight_movement",
    "build_grafted_model",
    "base_weights_hash",
    "gate0_identity",
    "gate1_awakening",
    "gate2_ablation",
    "gate3_collaboration",
    "gate4_context",
    "gate5_generation",
    "heldout_tripwire",
    "STATUS_PASS",
    "STATUS_FAIL",
    "STATUS_INVALID",
    "summarize_verdicts",
    "save_shards",
    "load_shards",
    "apply_shards",
    "rollback_expert",
    "TrainConfig",
    "run_training",
    "PACK_FORMAT_VERSION",
    "save_pack",
    "save_pack_from_shards",
    "load_pack",
    "mask_absent_experts",
    "ALGO_BASE_FILES",
    "ALGO_FROZEN_PARAMS",
    "BaseBindingError",
    "fingerprint_base_dir",
    "TOLERANCE_PRESETS",
    "compare_dumps",
    "compare_three",
    "dump_from_model",
    "load_dump",
    "make_dump",
    "save_dump",
]
