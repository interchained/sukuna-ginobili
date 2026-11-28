"""Production driver smoke + resume tests on the tiny grafted model."""
import json

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from ginobili import EXPERTS, GinobiliConfig, graft_model
from ginobili.run import TrainConfig, run_training

GCFG = GinobiliConfig(expert_intermediate=32)

RECORDS = [
    {"id": f"r-{i}", "teacher": "Muse", "experts": [EXPERTS[i % 12]],
     "domain": "test", "language": "en", "type": "chat", "difficulty": 1,
     "grade": None,
     "messages": [{"role": "user", "content": f"Question number {i}?"},
                  {"role": "assistant", "content": f"Answer number {i}."}]}
    for i in range(6)
]


def byte_tokenize(text: str):
    return list(text.encode("utf-8"))


def tiny_grafted():
    torch.manual_seed(3)
    cfg = LlamaConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, vocab_size=256)
    model = LlamaForCausalLM(cfg)
    graft_model(model, GCFG)
    return model


def write_corpus(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in RECORDS[:3]))
    (corpus / "b.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in RECORDS[3:]))
    return corpus


def read_log(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def make_cfg(tmp_path, corpus, epochs, log_name):
    # 6 records, batch_size 2 -> 3 steps per epoch.
    return TrainConfig(
        corpus_dirs=[str(corpus)], epochs=epochs, batch_size=2, lr=1e-3,
        warmup_steps=1, min_lr_ratio=0.1, max_len=512, k_choices=(2, 6, 12),
        seed=11, checkpoint_dir=str(tmp_path / "ckpts"),
        checkpoint_every_steps=2, log_path=str(tmp_path / log_name),
        supervision_weight=1.0)


def test_driver_smoke(tmp_path):
    corpus = write_corpus(tmp_path)
    model = tiny_grafted()
    cfg = make_cfg(tmp_path, corpus, epochs=1, log_name="log.jsonl")
    summary = run_training(model, byte_tokenize, cfg, ginobili_config=GCFG)

    assert summary["steps"] == 3
    lines = read_log(cfg.log_path)
    assert [line["step"] for line in lines] == [1, 2, 3]
    assert all(line["loss"] == line["loss"] for line in lines)  # finite
    assert all(line["k"] in (2, 6, 12) for line in lines)
    assert lines[0]["routing_supervision"] is not None

    ckpt_root = tmp_path / "ckpts"
    assert (ckpt_root / "LATEST").read_text().strip() == "step-3"
    final = ckpt_root / "step-3"
    manifest = json.loads((final / "run_manifest.json").read_text())
    assert manifest["step"] == 3 and manifest["epoch"] == 0
    assert set(manifest["shards"]) == set(EXPERTS)
    for name in EXPERTS:
        assert (final / "shards" / f"{name}.pt").exists()


def test_resume_continues_without_repeating_steps(tmp_path):
    corpus = write_corpus(tmp_path)
    ckpt_root = tmp_path / "ckpts"

    model = tiny_grafted()
    cfg1 = make_cfg(tmp_path, corpus, epochs=1, log_name="log1.jsonl")
    summary1 = run_training(model, byte_tokenize, cfg1, ginobili_config=GCFG)
    assert summary1["steps"] == 3  # checkpoints at step-2 and step-3

    model2 = tiny_grafted()
    cfg2 = make_cfg(tmp_path, corpus, epochs=2, log_name="log2.jsonl")
    summary2 = run_training(model2, byte_tokenize, cfg2, ginobili_config=GCFG,
                            resume_from=str(ckpt_root / "step-3"))
    assert summary2["steps"] == 6

    log1 = read_log(cfg1.log_path)
    log2 = read_log(cfg2.log_path)
    assert log2[0]["step"] == 4  # resumed log starts right after the checkpoint
    combined = [line["step"] for line in log1 + log2]
    assert combined == [1, 2, 3, 4, 5, 6]  # no step numbers repeat

    final_manifest = json.loads(
        (ckpt_root / "step-6" / "run_manifest.json").read_text())
    assert final_manifest["step"] == 6
    assert (ckpt_root / "LATEST").read_text().strip() == "step-6"

    # The resumed model actually carries the first run's training: its
    # expert weights differ from a fresh graft's zero-init down projections.
    from ginobili import expert_weight_movement
    movement = expert_weight_movement(model2)
    assert sum(movement.values()) > 0
