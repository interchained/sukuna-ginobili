"""Parity: an independent reference implementation of the PACK_FORMAT
math, written here from docs/PACK_FORMAT.md in plain torch, compared
against the grafted model's GraftedMLP forward.

Reference math (from the doc):
    y = F_frozen(z) + sum_{i in TopK} p_i * E_i(z)
    p = softmax(router(z)); selected experts weighted by RAW probs
    (no renormalization over top-k); k is FIXED per token (run-2 spec
    lock, 2026-11-29: adaptive widening disabled, widen_threshold = 0,
    so trainer, gates, and the llama.cpp runtime serve the same k).
    E_i(z) = W_d ( SiLU(W_g z) * (W_u z) ); F_frozen is Llama's SwiGLU MLP.
"""
import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from ginobili import GinobiliConfig, graft_model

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


def test_fixed_k_under_uncertainty():
    # Run-2 spec lock regression: with a dead-flat router (uniform
    # probs, top-6 mass = 0.5), run 1's widening drafted extra experts
    # on every token while the runtime served a fixed 6. Under the
    # locked default the bank must serve exactly the requested k.
    from ginobili.experts import ExpertBank
    torch.manual_seed(0)
    bank = ExpertBank(64, GinobiliConfig(expert_intermediate=32))
    with torch.no_grad():
        bank.router.weight.zero_()
    _, routing = bank(torch.randn(2, 5, 64))
    assert set(routing["k"].unique().tolist()) == {6}
    # The knob still exists for a future both-sides implementation:
    # an explicit 0.55 threshold widens on the same flat router.
    bank_w = ExpertBank(64, GinobiliConfig(expert_intermediate=32,
                                           widen_threshold=0.55))
    with torch.no_grad():
        bank_w.router.weight.zero_()
    _, routing_w = bank_w(torch.randn(2, 5, 64))
    assert int(routing_w["k"].max()) > 6
