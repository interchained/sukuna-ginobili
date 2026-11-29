#!/usr/bin/env python
"""CLI for the Ginobili production training driver (ginobili.run).

Examples:
  # Smoke run on a tiny random model with a built-in byte tokenizer:
  python scripts/train_ginobili.py --tiny --corpus corpus --epochs 1 \
      --checkpoint-dir /tmp/ginobili-ckpt

  # Real run:
  python scripts/train_ginobili.py --model meta-llama/Llama-3.1-8B-Instruct \
      --tokenizer meta-llama/Llama-3.1-8B-Instruct \
      --corpus corpus/claude-batches --corpus corpus/oracle-batches \
      --epochs 1 --lr 1e-3 --checkpoint-dir runs/ginobili-1

  # Resume from a checkpoint directory written by an earlier run:
  python scripts/train_ginobili.py ... --resume runs/ginobili-1/step-500
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from ginobili import GinobiliConfig, graft_model
from ginobili.run import TrainConfig, run_training


class ByteTokenizer:
    """Built-in tokenizer for --tiny smoke runs: UTF-8 bytes mod vocab."""

    def __init__(self, vocab_size: int = 256):
        self.vocab_size = vocab_size
        self.pad_token_id = 0

    def encode(self, text: str):
        return [b % self.vocab_size for b in text.encode("utf-8")]


def build_tiny():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, vocab_size=256)
    return LlamaForCausalLM(cfg), ByteTokenizer(256)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=None,
                    help="HF model name/path (omit with --tiny)")
    ap.add_argument("--corpus", action="append", required=True,
                    help="corpus directory of *.jsonl (repeatable)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--warmup-steps", type=int, default=0)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpoint-dir", default="checkpoints")
    ap.add_argument("--checkpoint-every-steps", type=int, default=100)
    ap.add_argument("--log-path", default="train_log.jsonl")
    ap.add_argument("--resume", default=None,
                    help="checkpoint dir (with run_manifest.json) to resume from")
    ap.add_argument("--tiny", action="store_true",
                    help="build the tiny smoke-test model + byte tokenizer")
    ap.add_argument("--tokenizer", default=None,
                    help="HF tokenizer name/path (defaults to --model)")
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--dtype", default="float32",
                    choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--supervision-weight", type=float, default=1.0)
    ap.add_argument("--bos-id", type=int, default=None,
                    help="BOS token id stamped once per record "
                         "(default: the tokenizer's bos_token_id)")
    ap.add_argument("--eos-id", type=int, default=None,
                    help="supervised EOS token id taught after every "
                         "assistant segment (default: 128009, Llama-3.1 "
                         "<|eot_id|> -- the id llama.cpp stops on, NOT "
                         "the tokenizer's eos_token_id 128001)")
    args = ap.parse_args(argv)

    gcfg = GinobiliConfig()
    if args.tiny:
        model, tokenizer = build_tiny()
        gcfg = GinobiliConfig(expert_intermediate=32)
        base_model_id = "tiny-smoke"
    else:
        if not args.model:
            ap.error("--model is required unless --tiny is given")
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model)
        base_model_id = args.model
    graft_model(model, gcfg)

    special = {}
    if args.bos_id is not None:
        special["bos_id"] = args.bos_id
    if args.eos_id is not None:
        special["eos_id"] = args.eos_id
    elif args.tiny:
        # The byte tokenizer has no in-vocab EOS; TrainConfig's 128009
        # default targets the real Llama tokenizer.
        special["eos_id"] = None
    train_cfg = TrainConfig(
        corpus_dirs=args.corpus,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        min_lr_ratio=args.min_lr_ratio,
        max_len=args.max_len,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_every_steps=args.checkpoint_every_steps,
        log_path=args.log_path,
        grad_checkpointing=args.grad_checkpointing,
        dtype=args.dtype,
        device=args.device,
        supervision_weight=args.supervision_weight,
        **special,
    )
    summary = run_training(model, tokenizer, train_cfg, ginobili_config=gcfg,
                           resume_from=args.resume, base_model_id=base_model_id)
    print(f"summary: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
