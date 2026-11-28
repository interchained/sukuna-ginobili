#!/usr/bin/env python
"""Export a Ginobili expert pack (pack.json + pack.safetensors) to GGUF.

The GGUF carries ONLY the pack tensors, in the llama.cpp Ginobili
arch form (see docs/PACK_FORMAT.md):

    blk.{L}.ffn_gate_inp.weight   router rows, present experts only
    blk.{L}.ffn_gate_exps.weight  experts stacked, leading expert dim
    blk.{L}.ffn_up_exps.weight
    blk.{L}.ffn_down_exps.weight

plus the ginobili.* metadata the runtime reads. It is a sidecar: it is
loaded alongside a stock base GGUF (llama.cpp --experts-pack), never
instead of one.

gguf-py is taken from the local llama.cpp checkout (GGUF_PY_PATH env
var overrides the location).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402


def _import_gguf():
    try:
        import gguf
        return gguf
    except ImportError:
        path = os.environ.get(
            "GGUF_PY_PATH",
            os.path.expanduser("~/workspace/llama.cpp/gguf-py"))
        sys.path.insert(0, path)
        import gguf
        return gguf


def export_pack_gguf(pack_dir: str, out_path: str) -> dict:
    gguf = _import_gguf()
    with open(os.path.join(pack_dir, "pack.json")) as f:
        manifest = json.load(f)
    tensors = load_file(os.path.join(pack_dir, "pack.safetensors"))

    arch = manifest["arch"]
    cfg = manifest["config"]
    indices = manifest["expert_indices"]
    n_layers = arch["num_layers"]
    hidden = arch["hidden_size"]
    expert_inter = arch["expert_intermediate"]

    writer = gguf.GGUFWriter(out_path, "ginobili")
    writer.add_name(f"ginobili-expert-pack-{manifest['base_model_id']}")
    writer.add_uint32("ginobili.expert_count", int(cfg["num_experts"]))
    writer.add_uint32("ginobili.expert_used_count", int(cfg["top_k"]))
    writer.add_uint32("ginobili.expert_feed_forward_length", int(expert_inter))
    writer.add_bool("ginobili.full_court", False)
    writer.add_uint32("ginobili.pack.format_version",
                      int(manifest["format_version"]))
    writer.add_string("ginobili.pack.base_model_id", manifest["base_model_id"])
    writer.add_key_value("ginobili.pack.expert_indices",
                         [int(i) for i in indices],
                         gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT32)
    writer.add_uint32("llama.block_count", int(n_layers))
    writer.add_uint32("llama.embedding_length", int(hidden))

    for layer in range(n_layers):
        router = tensors[f"layers.{layer}.bank.router.weight"]
        writer.add_tensor(f"blk.{layer}.ffn_gate_inp.weight",
                          router.numpy())
        for gguf_name, proj in (("ffn_gate_exps", "gate_proj"),
                                ("ffn_up_exps", "up_proj"),
                                ("ffn_down_exps", "down_proj")):
            # Stacked raw: gguf-py reverses dims on write, so the
            # nn.Linear weights land in the ggml layout the llama.cpp
            # ginobili loader consumes: gate/up [hidden, expert_inter,
            # n_expert], down [expert_inter, hidden, n_expert]. (A
            # per-slice transpose here swapped the first two dims and
            # the loader refused the pack; caught by the sidecar lane,
            # 2026-11-28.)
            stacked = torch.stack([
                tensors[f"layers.{layer}.bank.experts.{e}.{proj}.weight"]
                for e in indices
            ])
            writer.add_tensor(f"blk.{layer}.{gguf_name}.weight",
                              stacked.numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", required=True, help="expert pack directory")
    ap.add_argument("--out", required=True, help="output .gguf path")
    args = ap.parse_args()
    manifest = export_pack_gguf(args.pack, args.out)
    print(f"wrote {args.out}: {len(manifest['experts'])} experts "
          f"x {manifest['arch']['num_layers']} layers, "
          f"base {manifest['base_model_id']}")


if __name__ == "__main__":
    main()
