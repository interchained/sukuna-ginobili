"""Lane A: ginobili.model loader + base_weights_hash."""
import torch
from transformers import LlamaConfig

from ginobili.config import GinobiliConfig
from ginobili.graft import count_parameters, iter_banks
from ginobili.model import base_weights_hash, build_grafted_model

GINO = GinobiliConfig(expert_intermediate=32)


def tiny_config():
    return LlamaConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                       num_attention_heads=4, num_key_value_heads=2, vocab_size=256)


def build(seed=0):
    torch.manual_seed(seed)
    return build_grafted_model(tiny_config(), GINO)


def test_loader_from_llama_config_trainable_set():
    model, report = build()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert ".bank." in name, name
        else:
            assert ".bank." not in name, name
    assert report["trainable"] > 0 and report["frozen"] > 0


def test_loader_report_matches_manual_count():
    model, report = build()
    manual = count_parameters(model)
    assert report["total"] == manual["total"]
    assert report["trainable"] == manual["trainable"]
    assert report["frozen"] == manual["frozen"]
    # 2 layers x (12 experts x 3 x 64 x 32 + router 64 x 12)
    per_layer = 12 * 3 * 64 * 32 + 64 * 12
    assert report["trainable"] == 2 * per_layer
    assert report["hidden_size"] == 64
    assert report["num_layers"] == 2
    assert report["num_banks"] == 2
    assert report["banks_per_layer"] == [1, 1]
    assert report["num_experts_per_bank"] == 12
    assert report["expert_intermediate"] == 32
    assert len(list(iter_banks(model))) == 2


def test_loader_accepts_built_module_and_dtype_device():
    from transformers import LlamaForCausalLM
    torch.manual_seed(0)
    raw = LlamaForCausalLM(tiny_config())
    model, report = build_grafted_model(raw, GINO, dtype=torch.float32,
                                        device="cpu")
    assert model is raw
    assert report["num_banks"] == 2
    assert next(model.parameters()).dtype == torch.float32


def test_loader_rejects_bad_source():
    import pytest
    with pytest.raises(TypeError):
        build_grafted_model(12345, GINO)


def test_loader_verifies_freeze(monkeypatch):
    """If grafting left a non-bank param trainable, the loader must raise."""
    import pytest
    import ginobili.model as model_mod

    real_graft = model_mod.graft_model

    def bad_graft(model, config=None):
        real_graft(model, config)
        # Sabotage: unfreeze one backbone parameter.
        for name, p in model.named_parameters():
            if ".bank." not in name:
                p.requires_grad = True
                break
        return model

    monkeypatch.setattr(model_mod, "graft_model", bad_graft)
    torch.manual_seed(0)
    with pytest.raises(RuntimeError, match="outside the expert banks"):
        build_grafted_model(tiny_config(), GINO)


def test_base_weights_hash_stable_across_identical_seeds():
    m1, _ = build(seed=7)
    m2, _ = build(seed=7)
    assert base_weights_hash(m1) == base_weights_hash(m2)
    assert len(base_weights_hash(m1)) == 64


def test_base_weights_hash_ignores_bank_weights():
    m1, _ = build(seed=7)
    h_before = base_weights_hash(m1)
    with torch.no_grad():
        for _, bank in iter_banks(m1):
            bank.experts[0].down_proj.weight.add_(1.0)
            bank.router.weight.add_(0.5)
    assert base_weights_hash(m1) == h_before


def test_base_weights_hash_changes_when_base_weight_changes():
    m1, _ = build(seed=7)
    h_before = base_weights_hash(m1)
    with torch.no_grad():
        # A frozen backbone weight (embedding) — not a bank parameter.
        m1.model.embed_tokens.weight[0, 0] += 1.0
    assert base_weights_hash(m1) != h_before


def test_base_weights_hash_dtype_aware():
    m1, _ = build(seed=7)
    h32 = base_weights_hash(m1)
    m64 = m1.to(torch.float64)
    assert base_weights_hash(m64) != h32


def test_banks_align_to_bf16_backbone_dtype():
    # Regression (2026-11-28, found live on the B200): an HF backbone loads
    # in its config dtype (bf16 for Llama-3.1), while freshly grafted banks
    # are fp32 — the router died with "expected m1 and m2 to have the same
    # dtype". Banks must adopt the backbone dtype at graft time.
    from transformers import LlamaForCausalLM

    torch.manual_seed(0)
    stock = LlamaForCausalLM(tiny_config()).to(torch.bfloat16)
    model, _report = build_grafted_model(stock, GINO)
    for _idx, bank in iter_banks(model):
        for p in bank.parameters():
            assert p.dtype == torch.bfloat16
    ids = torch.randint(0, 256, (1, 8))
    out = model(ids)
    assert out.logits.dtype == torch.bfloat16
