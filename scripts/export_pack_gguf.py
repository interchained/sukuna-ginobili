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
    # Fail closed, same as the PyTorch loader: a pack with no base
    # fingerprint must not become a GGUF sidecar, because the
    # fingerprint is the only thing that binds the sidecar to the
    # exact base it was trained against (see ginobili.binding and
    # docs/PACK_FORMAT.md for the runtime contract).
    fingerprint = manifest.get("base_fingerprint") or \
        manifest.get("base_weights_hash")
    if not fingerprint:
        raise ValueError(
            "pack carries no base-model fingerprint; refusing to "
            "export an unbound pack (fail closed)")
    tensors = {k: v.float() for k, v in
               load_file(os.path.join(pack_dir, "pack.safetensors")).items()}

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
    writer.add_string("ginobili.pack.base_fingerprint", fingerprint)
    algorithm = manifest.get("base_fingerprint_algorithm")
    if algorithm:
        writer.add_string("ginobili.pack.base_fingerprint_algorithm",
                          algorithm)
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
            # Stacked WITHOUT transposing the slices: the llama.cpp
            # sidecar loader consumes the converter layout (gate/up
            # ggml dims [hidden, expert_inter, n_expert], down
            # [expert_inter, hidden, n_expert]). Transposing here was
            # the run-1 pack GGUF bug: the loader refused the shapes.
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
