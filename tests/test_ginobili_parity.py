"""Parity: an independent reference implementation of the PACK_FORMAT
math, written here from docs/PACK_FORMAT.md in plain torch, compared
against the grafted model's GraftedMLP forward.

Reference math (from the doc):
    y = F_frozen(z) + sum_{i in TopK} p_i * E_i(z)
    p = softmax(router(z)); selected experts weighted by RAW probs
    (no renormalization over top-k); widen k while the top-k mass is
    below 0.55 (steps continue while widened mass < 0.80), up to 12.
    E_i(z) = W_d ( SiLU(W_g z) * (W_u z) ); F_frozen is Llama's SwiGLU MLP.
"""
import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from ginobili import GinobiliConfig, graft_model

WIDEN_THRESHOLD = 0.55
FULL_COURT_K = 12
N_EXPERTS = 12


def reference_mlp(mlp, z, top_k=6, full_court=False):
    """mlp is a GraftedMLP; reads only its weights, reimplements the math."""
    base = mlp.base_mlp
    frozen = base.down_proj(F.silu(base.gate_proj(z)) * base.up_proj(z))

    bank = mlp.bank
    probs = F.softmax(F.linear(z, bank.router.weight), dim=-1)
    if full_court:
        ks = torch.full(probs.shape[:-1], FULL_COURT_K, dtype=torch.long)
    else:
        ks = torch.full(probs.shape[:-1], min(top_k, N_EXPERTS),
                        dtype=torch.long)
        sorted_probs, _ = probs.sort(dim=-1, descending=True)
        base_mass = sorted_probs[..., :min(top_k, N_EXPERTS)].sum(dim=-1)
        unsure = base_mass < WIDEN_THRESHOLD
        for cand in range(min(top_k, N_EXPERTS) + 1, FULL_COURT_K + 1):
            widen = unsure & (sorted_probs[..., :cand].sum(dim=-1)
                              < WIDEN_THRESHOLD + 0.25)
            ks = torch.where(widen, torch.full_like(ks, cand), ks)
            unsure = unsure & widen
    max_k = int(ks.max())
    vals, idx = probs.topk(max_k, dim=-1)

    branch = torch.zeros_like(z)
    for e, expert in enumerate(bank.experts):
        contrib = expert.down_proj(
            F.silu(expert.gate_proj(z)) * expert.up_proj(z))
        selected = (idx == e) & (
            torch.arange(max_k).reshape(
                *([1] * (idx.dim() - 1)), max_k) < ks.unsqueeze(-1))
        weight = torch.where(selected, vals, torch.zeros_like(vals))
        branch = branch + (contrib.unsqueeze(-2)
                           * weight.unsqueeze(-1)).sum(dim=-2)
    return frozen + branch


def tiny_grafted_double(seed=0):
    torch.manual_seed(seed)
    cfg = LlamaConfig(hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, vocab_size=256)
    model = LlamaForCausalLM(cfg)
    graft_model(model, GinobiliConfig(expert_intermediate=32))
    g = torch.Generator().manual_seed(99)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".bank." in name:
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    return model.double().eval()


def test_parity_default_topk():
    model = tiny_grafted_double()
    z = torch.randn(2, 7, 64, dtype=torch.float64,
                    generator=torch.Generator().manual_seed(5))
    for layer in model.model.layers:
        with torch.no_grad():
            got = layer.mlp(z)
        ref = reference_mlp(layer.mlp, z, top_k=6)
        assert torch.allclose(got, ref, atol=1e-6), (
            f"max diff {(got - ref).abs().max()}")


def test_parity_full_court():
    model = tiny_grafted_double()
    z = torch.randn(2, 7, 64, dtype=torch.float64,
                    generator=torch.Generator().manual_seed(6))
    for layer in model.model.layers:
        with torch.no_grad():
            got = layer.mlp.bank(z, full_court=True)[0] \
                + layer.mlp.base_mlp(z)
        ref = reference_mlp(layer.mlp, z, full_court=True)
        assert torch.allclose(got, ref, atol=1e-6), (
            f"max diff {(got - ref).abs().max()}")
