"""Production training driver for Ginobili.

Runs the grafted model over corpus directories of standard-shape JSONL
with the same loss math as ginobili.train.train_steps (LM loss +
supervision_weight * routing supervision + load_balance_weight * load
balance, reusing train._routing_terms), but production-shaped:

- AdamW over trainable (bank) parameters only, LambdaLR with linear
  warmup then cosine decay to `min_lr_ratio` of the base lr.
- Per-step k sampled from `k_choices`, exactly as train_steps does.
- Live progress: every step prints a human line and appends one JSON
  line to `log_path`.
- Checkpoints are per-expert shards (ginobili.shards) written to
  <checkpoint_dir>/step-<step>/ every `checkpoint_every_steps` and at
  each epoch end; <checkpoint_dir>/LATEST names the newest one.

Resume mechanism (deterministic replay / fast-forward):
  The batch sequence is a pure function of (seed, epoch): each epoch's
  DataLoader shuffles with a torch.Generator seeded `seed * 100003 +
  epoch`, and the per-step k sequence comes from random.Random(seed)
  drawn once per completed step. A checkpoint manifest records the
  global completed `step` and the `epoch` it was taken in. On resume we
  restore model + optimizer via shards.apply_shards (all experts),
  restore the scheduler position from the manifest, advance the k RNG
  by `step` draws, then regenerate the epochs from the manifest epoch
  onward and skip the first `step - epoch * steps_per_epoch` batches of
  the first epoch (an end-of-epoch checkpoint rolls over to the next
  epoch with zero skips). No completed step is replayed and no step
  number repeats in the logs.
"""
import json
import math
import random
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from . import shards as shards_mod
from .config import GinobiliConfig
from .data import GinobiliDataset, collate, load_corpus, tokenize_fn_for
from .graft import graft_model, iter_banks, set_top_k
from .train import _routing_terms

_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16,
           "float16": torch.float16}


@dataclass
class TrainConfig:
    corpus_dirs: list = field(default_factory=list)
    epochs: int = 1
    batch_size: int = 8
    lr: float = 1e-3
    warmup_steps: int = 0
    min_lr_ratio: float = 0.1
    max_len: int = 2048
    bos_id: int = None  # None -> tokenizer.bos_token_id
    # Deliberate, NOT the tokenizer default: Llama-3.1's
    # tokenizer.eos_token_id is 128001 (<|end_of_text|>), but Instruct
    # generation stops on 128009 (<|eot_id|>) -- the id llama.cpp treats
    # as stop. Teach the id the runtime actually stops on. None falls
    # back to tokenizer.eos_token_id.
    eos_id: int = 128009
    k_choices: tuple = (4, 6, 8, 12)
    seed: int = 0
    checkpoint_dir: str = "checkpoints"
    checkpoint_every_steps: int = 100
    log_path: str = "train_log.jsonl"
    grad_checkpointing: bool = False
    dtype: str = "float32"
    device: str = "cpu"
    supervision_weight: float = 1.0


def _tokenize_fn(tokenizer):
    """Special-token-free tokenize callable (see data.tokenize_fn_for).

    Run 1 wrapped plain `tokenizer.encode`, stamping a BOS on every
    segment; the dataset owns BOS/EOS now and the tokenizer adds none.
    """
    return tokenize_fn_for(tokenizer)


def _resolve_special_ids(tokenizer, train_cfg: TrainConfig):
    """Resolve the (bos_id, eos_id) the dataset will stamp.

    Config wins; a None field falls back to the tokenizer's own id.
    The TrainConfig eos default (128009) deliberately overrides
    tokenizer.eos_token_id (128001 for Llama-3.1): the model must be
    taught the stop id the runtime stops on, not the tokenizer's
    generic end-of-text id.
    """
    bos_id = train_cfg.bos_id
    if bos_id is None:
        bos_id = getattr(tokenizer, "bos_token_id", None)
    eos_id = train_cfg.eos_id
    if eos_id is None:
        eos_id = getattr(tokenizer, "eos_token_id", None)
    return bos_id, eos_id


def _pad_id(tokenizer) -> int:
    return int(getattr(tokenizer, "pad_token_id", 0) or 0)


def _load_records(corpus_dirs) -> list:
    records = []
    for entry in corpus_dirs:
        path = Path(entry)
        files = [path] if path.is_file() else sorted(path.glob("*.jsonl"))
        for f in files:
            records.extend(load_corpus(str(f)))
    return records


def _lr_lambda(warmup_steps: int, total_steps: int, min_lr_ratio: float):
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine
    return lr_lambda


def run_training(model, tokenizer, train_cfg: TrainConfig,
                 ginobili_config: GinobiliConfig | None = None,
                 resume_from: str | None = None,
                 base_model_id: str | None = None) -> dict:
    """Train `model` per `train_cfg`; returns a summary dict.

    The model is grafted in place if it has no expert banks yet.
    `resume_from` is a checkpoint directory produced by an earlier run
    (containing run_manifest.json + shards/).
    """
    gcfg = ginobili_config or GinobiliConfig()
    if not list(iter_banks(model)):
        graft_model(model, gcfg)

    device = torch.device(train_cfg.device)
    dtype = _DTYPES[train_cfg.dtype]
    if dtype != torch.float32:
        model = model.to(dtype)
    model = model.to(device)
    if train_cfg.grad_checkpointing:
        try:
            model.gradient_checkpointing_enable()
        except TypeError:
            try:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False})
            except Exception:
                pass
        except Exception:
            pass

    records = _load_records(train_cfg.corpus_dirs)
    if not records:
        raise ValueError(f"no corpus records found in {train_cfg.corpus_dirs}")
    bos_id, eos_id = _resolve_special_ids(tokenizer, train_cfg)
    dataset = GinobiliDataset(records, _tokenize_fn(tokenizer),
                              max_len=train_cfg.max_len,
                              bos_id=bos_id, eos_id=eos_id)
    steps_per_epoch = math.ceil(len(dataset) / train_cfg.batch_size)
    total_steps = steps_per_epoch * train_cfg.epochs
    pad_id = _pad_id(tokenizer)
    collate_fn = partial(collate, pad_id=pad_id)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=train_cfg.lr)
    lr_lambda = _lr_lambda(train_cfg.warmup_steps, total_steps,
                           train_cfg.min_lr_ratio)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ---- resume: restore weights/optimizer/scheduler/RNG position ----
    global_step = 0
    start_epoch = 0
    skip_in_epoch = 0
    if resume_from is not None:
        manifest, shard_map = shards_mod.load_shards(resume_from)
        shards_mod.apply_shards(model, optimizer, shard_map, manifest)
        global_step = int(manifest["step"])
        start_epoch = int(manifest["epoch"])
        skip_in_epoch = global_step - start_epoch * steps_per_epoch
        if skip_in_epoch >= steps_per_epoch:  # end-of-epoch checkpoint
            start_epoch += 1
            skip_in_epoch = 0
        sched_state = manifest.get("scheduler") or {}
        last_epoch = sched_state.get("last_epoch")
        if last_epoch is not None:
            scheduler.last_epoch = int(last_epoch)
            for group, base in zip(optimizer.param_groups, scheduler.base_lrs):
                group["lr"] = base * lr_lambda(int(last_epoch))
            scheduler._last_lr = [g["lr"] for g in optimizer.param_groups]
        print(f"[resume] restored step={global_step} epoch={start_epoch} "
              f"skip={skip_in_epoch} from {resume_from}", flush=True)

    rng = random.Random(train_cfg.seed)
    for _ in range(global_step):  # keep the k sequence aligned with train_steps
        rng.choice(train_cfg.k_choices)

    ckpt_root = Path(train_cfg.checkpoint_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_path = Path(train_cfg.log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoints = []
    last_saved_step = None

    def save_checkpoint(epoch: int):
        nonlocal last_saved_step
        name = f"step-{global_step}"
        shards_mod.save_shards(ckpt_root / name, model, optimizer,
                               step=global_step, epoch=epoch, config=gcfg,
                               base_model_id=base_model_id, scheduler=scheduler)
        (ckpt_root / "LATEST").write_text(name + "\n")
        checkpoints.append(name)
        last_saved_step = global_step
        print(f"[checkpoint] {name} (epoch {epoch})", flush=True)

    model.train()
    final_loss = None
    final_lm_loss = None
    with open(log_path, "a") as log_file:
        for epoch in range(start_epoch, train_cfg.epochs):
            generator = torch.Generator()
            generator.manual_seed(train_cfg.seed * 100003 + epoch)
            loader = DataLoader(dataset, batch_size=train_cfg.batch_size,
                                shuffle=True, generator=generator,
                                collate_fn=collate_fn)
            skip = skip_in_epoch if epoch == start_epoch else 0
            for batch_idx, batch in enumerate(loader):
                if batch_idx < skip:
                    continue
                k = rng.choice(train_cfg.k_choices)
                set_top_k(model, k)
                batch = {key: (val.to(device) if torch.is_tensor(val) else val)
                         for key, val in batch.items()}
                out = model(input_ids=batch["input_ids"], labels=batch["labels"])
                sup, lb = _routing_terms(model, batch["expert_targets"], gcfg)
                loss = out.loss
                if sup is not None:
                    loss = (loss + train_cfg.supervision_weight * sup
                            + gcfg.load_balance_weight * lb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
                global_step += 1
                final_loss = float(loss.detach())
                final_lm_loss = float(out.loss.detach())
                lr_now = float(scheduler.get_last_lr()[0])
                entry = {
                    "step": global_step,
                    "epoch": epoch,
                    "loss": final_loss,
                    "lm_loss": float(out.loss.detach()),
                    "routing_supervision": None if sup is None else float(sup.detach()),
                    "load_balance": None if lb is None else float(lb.detach()),
                    "lr": lr_now,
                    "k": k,
                }
                log_file.write(json.dumps(entry) + "\n")
                log_file.flush()
                print(f"step {global_step}/{total_steps} epoch {epoch} "
                      f"loss {entry['loss']:.4f} lm {entry['lm_loss']:.4f} "
                      f"sup {entry['routing_supervision']} "
                      f"lb {entry['load_balance']} lr {lr_now:.2e} k {k}",
                      flush=True)
                if (train_cfg.checkpoint_every_steps > 0
                        and global_step % train_cfg.checkpoint_every_steps == 0):
                    save_checkpoint(epoch)
            if last_saved_step != global_step:
                save_checkpoint(epoch)
    set_top_k(model, None)

    summary = {
        "steps": global_step,
        "epochs_completed": train_cfg.epochs,
        "steps_per_epoch": steps_per_epoch,
        "records": len(records),
        "bos_id": bos_id,
        "eos_id": eos_id,
        "final_loss": final_loss,
        "final_lm_loss": final_lm_loss,
        "checkpoints": checkpoints,
        "checkpoint_dir": str(ckpt_root),
        "log_path": str(log_path),
        "resumed_from": resume_from,
    }
    print(f"[done] steps={global_step} final_loss={final_loss} "
          f"final_lm_loss={final_lm_loss} "
          f"checkpoints={checkpoints}", flush=True)
    return summary
