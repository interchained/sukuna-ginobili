#!/usr/bin/env python
"""Gate 0 identity harness: stock vs freshly-grafted logits must match exactly.

Usage:
    python scripts/gate0_identity.py --tiny
    python scripts/gate0_identity.py --model <hf-path-or-name>
    python scripts/gate0_identity.py --config-json tiny.json

The stock model is deep-copied *before* grafting, so the comparison is
between two independent objects. Default prompts are fixed token
sequences generated deterministically (seed 0), so the harness runs
without a tokenizer. Prints a JSON verdict; exit 0 on PASS, 1 on FAIL.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from ginobili.config import GinobiliConfig
from ginobili.gates import gate0_identity
from ginobili.model import build_grafted_model

TINY = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, vocab_size=256)


def default_prompts(vocab_size=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, vocab_size, (n,), generator=g)
            for n in (8, 16, 16)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=None,
                    help="HF path/name of the stock backbone")
    ap.add_argument("--tiny", action="store_true",
                    help="use the tiny test LlamaConfig (CPU smoke test)")
    ap.add_argument("--config-json", default=None,
                    help="JSON file with LlamaConfig fields for a custom tiny model")
    ap.add_argument("--prompts", nargs="*", default=None,
                    help="space-separated token-id sequences, comma-separated ids "
                         "(e.g. '1,2,3' '4,5,6'); default: deterministic sequences")
    ap.add_argument("--expert-intermediate", type=int, default=None,
                    help="override GinobiliConfig.expert_intermediate (smoke tests)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)

    if args.config_json:
        spec = json.loads(Path(args.config_json).read_text())
        stock = LlamaForCausalLM(LlamaConfig(**spec))
        vocab = stock.config.vocab_size
    elif args.model:
        from transformers import AutoModelForCausalLM
        stock = AutoModelForCausalLM.from_pretrained(args.model)
        vocab = stock.config.vocab_size
    elif args.tiny:
        stock = LlamaForCausalLM(LlamaConfig(**TINY))
        vocab = TINY["vocab_size"]
    else:
        ap.error("one of --model, --tiny, or --config-json is required")

    if args.prompts:
        prompts = [torch.tensor([int(x) for x in p.split(",") if x != ""],
                                dtype=torch.long) for p in args.prompts]
    else:
        prompts = default_prompts(vocab_size=vocab, seed=args.seed)

    cfg_kwargs = {}
    if args.expert_intermediate is not None:
        cfg_kwargs["expert_intermediate"] = args.expert_intermediate
    elif args.tiny or args.config_json:
        cfg_kwargs["expert_intermediate"] = 32
    config = GinobiliConfig(**cfg_kwargs)

    grafted_source = copy.deepcopy(stock)
    grafted, report = build_grafted_model(grafted_source, config)

    verdict = gate0_identity(stock, grafted, prompts)
    verdict["details"]["report"] = report
    verdict["details"]["source"] = (
        args.model or ("tiny" if args.tiny else args.config_json))
    print(json.dumps(verdict, indent=2))
    return 0 if verdict["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
