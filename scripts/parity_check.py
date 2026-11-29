#!/usr/bin/env python
"""Gate 0 parity harness: three-way numerical comparison (manual tool).

Extends scripts/gate0_identity.py along the serving path. Teacher-forced
on identical tokenized inputs:

    A = PyTorch checkpoint      B = unquantized GGUF (llama.cpp)
    C = quantized GGUF (production config)

A->B isolates implementation correctness; B->C isolates the
quantization effect. See docs/GATE0_PARITY.md and ginobili/parity.py
for the dump contract a llama.cpp-side producer must emit for B/C.

Usage:
    # Produce an A dump from a checkpoint (or a tiny smoke model):
    python scripts/parity_check.py dump-a --tiny --out a.npz
    python scripts/parity_check.py dump-a --model <hf-path> \
        --checkpoint <step-dir-or-state-dict.pt> --tokens 128000,9906,25 \
        --out a.npz

    # Compare dumps (B/C dumps are produced on the runtime machine):
    python scripts/parity_check.py compare --a a.npz --b b.npz --c c.npz \
        --preset-ab strict --preset-bc q4_k_m

Exit codes for compare: 0 = PASS, 1 = FAIL, 2 = INVALID.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from ginobili.config import GinobiliConfig
from ginobili.model import build_grafted_model
from ginobili.parity import (TOLERANCE_PRESETS, apply_checkpoint,
                             compare_three, dump_from_model, format_report,
                             load_dump, save_dump)

TINY = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, vocab_size=256)


def default_tokens(vocab_size, seed=0, lengths=(8,)):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab_size, (lengths[0],), generator=g).tolist()


def cmd_dump_a(args) -> int:
    torch.manual_seed(args.seed)
    if args.config_json:
        spec = json.loads(Path(args.config_json).read_text())
        source = LlamaConfig(**spec)
    elif args.model:
        source = args.model
    elif args.tiny:
        source = LlamaConfig(**TINY)
    else:
        print("dump-a: one of --model, --tiny, --config-json is required",
              file=sys.stderr)
        return 2

    gcfg = GinobiliConfig()
    if args.expert_intermediate is not None:
        gcfg.expert_intermediate = args.expert_intermediate
    if args.num_experts is not None:
        gcfg.num_experts = args.num_experts
    model, _report = build_grafted_model(source, gcfg)
    if args.checkpoint:
        apply_checkpoint(model, args.checkpoint)

    if args.tokens:
        tokens = [int(x) for x in args.tokens.split(",") if x != ""]
    else:
        tokens = default_tokens(model.config.vocab_size, seed=args.seed)
    dump = dump_from_model(model, tokens, k=args.k, eot_id=args.eot_id,
                           side="A", label=args.label or "A",
                           source=args.source_desc or str(source))
    save_dump(dump, args.out)
    print(f"wrote {args.out}: T={len(tokens)} k={dump['meta']['k']} "
          f"layers={dump['meta']['num_layers']} "
          f"routing={'expert_ids' in dump} "
          f"residuals={'residual_norms' in dump}")
    return 0


def _tolerances(args, which: str):
    preset = getattr(args, f"preset_{which}")
    tol = dict(TOLERANCE_PRESETS[preset])
    if args.tolerances_json:
        overrides = json.loads(Path(args.tolerances_json).read_text())
        tol.update(overrides.get(which.upper().replace('_', '->'), {}))
        tol.update(overrides.get("shared", {}))
    return tol


def cmd_compare(args) -> int:
    a = load_dump(args.a)
    b = load_dump(args.b)
    c = load_dump(args.c) if args.c else None
    report = compare_three(a, b, c, tol_ab=_tolerances(args, "ab"),
                           tol_bc=_tolerances(args, "bc"))
    print(format_report(report))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"report written to {args.out}")
    return {"PASS": 0, "FAIL": 1, "INVALID": 2}[report["verdict"]]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("dump-a", help="produce an A (PyTorch) dump")
    d.add_argument("--model", default=None, help="HF path/name of the backbone")
    d.add_argument("--tiny", action="store_true",
                   help="tiny test LlamaConfig (CPU smoke)")
    d.add_argument("--config-json", default=None,
                   help="JSON file with LlamaConfig fields")
    d.add_argument("--checkpoint", default=None,
                   help="state_dict .pt to load into the grafted model "
                        "(e.g. a training checkpoint's weights file)")
    d.add_argument("--tokens", default=None,
                   help="comma-separated token ids; default: deterministic "
                        "seeded sequence")
    d.add_argument("--k", type=int, default=None,
                   help="fixed routing width (default: config top_k)")
    d.add_argument("--eot-id", type=int, default=128009)
    d.add_argument("--expert-intermediate", type=int, default=None)
    d.add_argument("--num-experts", type=int, default=None)
    d.add_argument("--label", default=None)
    d.add_argument("--source-desc", default=None,
                   help="free-text provenance recorded in the dump")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--out", required=True)
    d.set_defaults(fn=cmd_dump_a)

    c = sub.add_parser("compare", help="compare dumps (A->B, B->C)")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    c.add_argument("--c", default=None)
    c.add_argument("--preset-ab", default="strict",
                   choices=sorted(TOLERANCE_PRESETS))
    c.add_argument("--preset-bc", default="q4_k_m",
                   choices=sorted(TOLERANCE_PRESETS))
    c.add_argument("--tolerances-json", default=None,
                   help='JSON overrides: {"A->B": {...}, "B->C": {...}, '
                        '"shared": {...}}')
    c.add_argument("--out", default=None, help="write the JSON report here")
    c.set_defaults(fn=cmd_compare)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
