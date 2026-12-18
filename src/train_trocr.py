"""Full fine-tune of a TrOCR checkpoint on the train split.

* Same preprocessing as inference (``crop_word``) + light augmentation.
* fp16 autocast + GradScaler (T4 has no bf16).
* After every epoch: greedy decode of val_seen and val_unseen, CER and accuracy
  with the same cleanup/normalisation as evaluation. The checkpoint with the
  lowest mean CER over the two val splits is kept; early stop on patience.

Caveat recorded in docs: early stopping uses val, so val numbers of the chosen
checkpoint are slightly optimistic.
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
from src.models.common import clean_generation


def decoder_tokens(model, tok) -> tuple[int, int, int]:
    """(start, eos, pad) ids as ``generate()`` will use them.

    transformers 5 keeps these on ``generation_config`` only; older versions also
    mirror them on ``config``. Training must start the decoder with the same token
    generation does, otherwise train and inference disagree.
    """
    def pick(*vals):
        return next(v for v in vals if v is not None)

    gc, cfg = model.generation_config, model.config
    start = pick(getattr(gc, "decoder_start_token_id", None), getattr(cfg, "decoder_start_token_id", None),
                 tok.eos_token_id)
    eos = pick(getattr(gc, "eos_token_id", None), tok.eos_token_id)
    pad = pick(getattr(gc, "pad_token_id", None), getattr(cfg, "pad_token_id", None), tok.pad_token_id)
    eos = eos[0] if isinstance(eos, (list, tuple)) else eos
    return start, eos, pad


def encode_target(tok, text: str, start: int, eos: int, pad: int, max_len: int) -> tuple[list[int], list[int]]:
    """decoder_input_ids = [start] + body, labels = body + [eos]; padded to max_len (labels pad = -100)."""
    body = tok(text, add_special_tokens=False).input_ids[: max_len - 1]
    dec = [start] + body
    lab = body + [eos]
    fill = max_len - len(lab)
    return dec + [pad] * fill, lab + [-100] * fill


class OCRDataset(Dataset):
    def __init__(self, items, processor, train: bool, tokens: tuple[int, int, int], max_len: int = 32,
                 seed: int = 0):
        self.items, self.processor, self.train, self.max_len = items, processor, train, max_len
        self.seed, self.tokens = seed, tokens

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, text = self.items[i]
        img = preprocess(path)
        if self.train:
            # torch.initial_seed() differs per worker and per epoch but is derived from
            # torch.manual_seed(seed), so augmentation is reproducible across reruns.
            img = augment(img, random.Random(hash((self.seed, i, torch.initial_seed()))))
        pv = self.processor(images=img, return_tensors="pt").pixel_values[0]
        dec, lab = encode_target(self.processor.tokenizer, text, *self.tokens, self.max_len)
        return pv, torch.tensor(dec), torch.tensor(lab)


def _collate(batch):
    pv, dec, labels = zip(*batch)
    return torch.stack(pv), torch.stack(dec), torch.stack(labels)


@torch.inference_mode()
def greedy_eval(model, processor, items, device, bs: int = 32, fp16: bool = True) -> dict:
    model.eval()
    preds = []
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]
        pv = processor(images=[preprocess(p) for p, _ in chunk], return_tensors="pt").pixel_values.to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16 and device == "cuda"):
            out = model.generate(pv, max_new_tokens=24, num_beams=1)
        preds += [clean_generation(t) for t in processor.batch_decode(out, skip_special_tokens=True)]
    gts = [t for _, t in items]
    return {
        "acc": sum(norm(p) == norm(g) for p, g in zip(preds, gts)) / len(gts),
        "cer": sum(cer(p, g) for p, g in zip(preds, gts)) / len(gts),
        "examples": list(zip(preds[:5], gts[:5])),
    }


def train(model_id: str, train_items, val_sets: dict, out_dir: str, epochs: int = 15, batch_size: int = 16,
          grad_accum: int = 1, lr: float = 3e-5, warmup_frac: float = 0.05, weight_decay: float = 0.01,
          patience: int = 3, seed: int = 42, fp16: bool = True, num_workers: int = 2,
          grad_ckpt: bool = False) -> list[dict]:
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel, get_linear_schedule_with_warmup

    random.seed(seed)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fp16 = fp16 and device == "cuda"

    processor = TrOCRProcessor.from_pretrained(model_id)
    model = VisionEncoderDecoderModel.from_pretrained(model_id)
    tokens = decoder_tokens(model, processor.tokenizer)
    start, eos, pad = tokens
    model.generation_config.decoder_start_token_id = start
    model.generation_config.eos_token_id = eos
    model.generation_config.pad_token_id = pad
    print(f"decoder tokens: start={start} eos={eos} pad={pad}")
    if grad_ckpt:  # trade ~30% speed for activation memory (TrOCR-large on a 16 GB T4)
        model.gradient_checkpointing_enable()
    model.to(device)

    dl = DataLoader(OCRDataset(train_items, processor, train=True, tokens=tokens, seed=seed),
                    batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=_collate,
                    drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total = epochs * math.ceil(len(dl) / grad_accum)
    sched = get_linear_schedule_with_warmup(opt, int(warmup_frac * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    history, best, bad = [], float("inf"), 0
    for ep in range(1, epochs + 1):
        model.train()
        t0, run_loss, n = time.time(), 0.0, 0
        opt.zero_grad(set_to_none=True)
        for step, (pv, dec, labels) in enumerate(dl, 1):
            with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                logits = model(pixel_values=pv.to(device), decoder_input_ids=dec.to(device)).logits
            loss = torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), labels.to(device).flatten(),
                                                     ignore_index=-100)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {ep} step {step}; retry with fp16=False")
            scaler.scale(loss / grad_accum).backward()
            if step % grad_accum == 0 or step == len(dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            run_loss, n = run_loss + loss.item(), n + 1

        rec = {"epoch": ep, "train_loss": round(run_loss / n, 4), "minutes": round((time.time() - t0) / 60, 2)}
        for name, items in val_sets.items():
            m = greedy_eval(model, processor, items, device, fp16=fp16)
            rec[f"{name}_acc"], rec[f"{name}_cer"] = round(m["acc"], 4), round(m["cer"], 4)
        monitor = sum(rec[f"{k}_cer"] for k in val_sets) / len(val_sets)
        rec["monitor_cer"] = round(monitor, 4)
        improved = monitor < best
        if improved:
            best, bad = monitor, 0
            model.save_pretrained(out)
            processor.save_pretrained(out)
        else:
            bad += 1
        rec["saved"] = improved
        history.append(rec)
        print(json.dumps(rec))
        (out / "history.json").write_text(json.dumps(history, indent=1))
        if bad >= patience:
            print(f"early stop after epoch {ep} (best monitor CER {best:.4f})")
            break
    return history
