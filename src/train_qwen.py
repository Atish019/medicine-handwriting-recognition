"""LoRA SFT of Qwen2.5-VL on the train split.

* Same prompt and preprocessing as zero-shot inference (``src.models.qwen_vl``),
  plus the same light augmentation as TrOCR.
* LoRA on the language model only (attention + MLP projections); the vision
  tower stays frozen. Base weights in fp16 (T4 has no bf16), adapters in fp32,
  fp16 autocast + GradScaler, gradient checkpointing.
* Loss only on the answer tokens (everything up to ``<|im_start|>assistant\\n``
  and padding is masked).
* Greedy val decode ``evals_per_epoch`` times per epoch: fine-tuned TrOCR showed
  that unseen accuracy peaks early and later epochs mostly memorise train names,
  so checkpoints are compared at a finer grain than one epoch. The adapter with
  the lowest mean val CER is kept.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from src.data import augment, preprocess
from src.lexicon import norm
from src.metrics import cer
from src.models.common import clean_generation, dtype_kwargs
from src.prompts import PROMPT

# every attention/MLP projection whose module path does not go through the vision tower
LORA_TARGETS = r"^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
ASSISTANT_MARKER = "<|im_start|>assistant\n"


def messages(answer: str | None = None) -> list[dict]:
    m = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    if answer is not None:
        m.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return m


def _find_last(seq: list[int], sub: list[int]) -> int:
    for s in range(len(seq) - len(sub), -1, -1):
        if seq[s:s + len(sub)] == sub:
            return s
    raise ValueError("assistant marker not found in chat template output")


class SFTDataset(Dataset):
    def __init__(self, items, train: bool, seed: int = 0):
        self.items, self.train, self.seed = items, train, seed

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, text = self.items[i]
        img = preprocess(path)
        if self.train:
            img = augment(img, random.Random(hash((self.seed, i, torch.initial_seed()))))
        return img, text


class Collator:
    """Batches (image, answer) pairs into model inputs with answer-only labels."""

    def __init__(self, processor):
        self.p = processor
        self.marker = processor.tokenizer(ASSISTANT_MARKER, add_special_tokens=False).input_ids

    def __call__(self, batch):
        imgs, texts = zip(*batch)
        chats = [self.p.apply_chat_template(messages(t), tokenize=False) for t in texts]
        self.p.tokenizer.padding_side = "right"
        enc = self.p(text=chats, images=list(imgs), return_tensors="pt", padding=True)
        labels = torch.full_like(enc["input_ids"], -100)
        for r, ids in enumerate(enc["input_ids"].tolist()):
            start = _find_last(ids, self.marker) + len(self.marker)
            labels[r, start:] = enc["input_ids"][r, start:]
        labels[enc["attention_mask"] == 0] = -100
        enc["labels"] = labels
        return enc


@torch.inference_mode()
def greedy_eval(model, processor, items, device, bs: int = 8, max_new_tokens: int = 24) -> dict:
    model.eval()
    processor.tokenizer.padding_side = "left"
    chat = processor.apply_chat_template(messages(), add_generation_prompt=True, tokenize=False)
    preds = []
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]
        enc = processor(text=[chat] * len(chunk), images=[preprocess(p) for p, _ in chunk],
                        return_tensors="pt", padding=True).to(device)
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        gen = out[:, enc["input_ids"].shape[1]:]
        preds += [clean_generation(t) for t in processor.batch_decode(gen, skip_special_tokens=True)]
    gts = [t for _, t in items]
    return {
        "acc": sum(norm(p) == norm(g) for p, g in zip(preds, gts)) / len(gts),
        "cer": sum(cer(p, g) for p, g in zip(preds, gts)) / len(gts),
        "examples": list(zip(preds[:5], gts[:5])),
    }


def train(model_id: str, train_items, val_sets: dict, out_dir: str, epochs: int = 2, batch_size: int = 4,
          grad_accum: int = 2, lr: float = 2e-4, r: int = 16, alpha: int = 32, dropout: float = 0.05,
          warmup_frac: float = 0.05, weight_decay: float = 0.0, evals_per_epoch: int = 2, patience: int = 2,
          seed: int = 42, fp16: bool = True, num_workers: int = 2, max_pixels: int = 448 * 448,
          min_pixels: int = 64 * 28 * 28, eval_bs: int = 8, max_steps: int | None = None) -> list[dict]:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor, get_linear_schedule_with_warmup

    random.seed(seed)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fp16 = fp16 and device == "cuda"

    processor = AutoProcessor.from_pretrained(model_id, min_pixels=min_pixels, max_pixels=max_pixels)
    dtype = torch.float16 if fp16 else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(model_id, **dtype_kwargs(dtype)).to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                                             target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:  # GradScaler cannot unscale fp16 grads: keep adapters in fp32
        p.data = p.data.float()
    model.print_trainable_parameters()

    dl = DataLoader(SFTDataset(train_items, train=True, seed=seed), batch_size=batch_size, shuffle=True,
                    num_workers=num_workers, collate_fn=Collator(processor), drop_last=True)
    steps_per_epoch = len(dl) if max_steps is None else min(len(dl), max_steps)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    total = epochs * math.ceil(steps_per_epoch / grad_accum)
    sched = get_linear_schedule_with_warmup(opt, int(warmup_frac * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    eval_at = {round(steps_per_epoch * k / evals_per_epoch) for k in range(1, evals_per_epoch + 1)}

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    history, best, bad = [], float("inf"), 0
    t0, run_loss, n = time.time(), 0.0, 0

    def evaluate(ep: int, step: int) -> bool:
        nonlocal best, bad, t0, run_loss, n
        rec = {"epoch": round(ep - 1 + step / steps_per_epoch, 2), "train_loss": round(run_loss / max(n, 1), 4),
               "minutes": round((time.time() - t0) / 60, 2)}
        for name, items in val_sets.items():
            m = greedy_eval(model, processor, items, device, bs=eval_bs)
            rec[f"{name}_acc"], rec[f"{name}_cer"] = round(m["acc"], 4), round(m["cer"], 4)
        monitor = sum(rec[f"{k}_cer"] for k in val_sets) / len(val_sets)
        rec["monitor_cer"] = round(monitor, 4)
        rec["saved"] = monitor < best
        if rec["saved"]:
            best, bad = monitor, 0
            model.save_pretrained(out)
            processor.save_pretrained(out)
        else:
            bad += 1
        history.append(rec)
        print(json.dumps(rec), flush=True)
        (out / "history.json").write_text(json.dumps(history, indent=1))
        model.train()
        t0, run_loss, n = time.time(), 0.0, 0
        return bad >= patience

    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        for step, batch in enumerate(dl, 1):
            if step > steps_per_epoch:
                break
            batch = batch.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {ep} step {step}")
            scaler.scale(loss / grad_accum).backward()
            if step % grad_accum == 0 or step == steps_per_epoch:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            run_loss, n = run_loss + loss.item(), n + 1
            if step % 50 == 0:
                print(f"  ep{ep} step {step}/{steps_per_epoch} loss {run_loss / n:.4f}", flush=True)
            if step in eval_at and evaluate(ep, step):
                print(f"early stop at epoch {ep} step {step} (best monitor CER {best:.4f})")
                return history
    return history
