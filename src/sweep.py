"""Run a model over a list of images, save its candidates, score them.

Scoring rows per (model, split):
  * raw            - the model's top-1 text as-is
  * naive_snap     - top-1 replaced by lexicon.resolve() when it resolves
                     (L_train and L_full). This is the *naive* policy: Phase 3
                     replaces it with a margin-based one. Comparing raw vs naive
                     shows how much a lexicon helps and how much danger it adds.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from src.lexicon import Lexicon
from src.metrics import per_item, report


def run_model(model, paths, load_fn, batch_size: int = 16, log_every: int = 10) -> tuple[dict, float]:
    """Returns ({filename: [(text, score), ...]}, seconds per image)."""
    preds, t0 = {}, time.time()
    for b, i in enumerate(range(0, len(paths), batch_size)):
        chunk = paths[i:i + batch_size]
        out = model.predict([load_fn(p) for p in chunk])
        for p, cands in zip(chunk, out, strict=True):
            preds[Path(p).name] = [(str(t), float(s)) for t, s in cands]
        if log_every and b % log_every == 0:
            print(f"  {i + len(chunk)}/{len(paths)}  e.g. {Path(chunk[0]).name} -> {out[0][:1]}")
    return preds, (time.time() - t0) / max(len(paths), 1)


def save_preds(preds: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for fn in sorted(preds):
            f.write(json.dumps({"filename": fn, "candidates": preds[fn]}, ensure_ascii=False) + "\n")


def load_preds(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return {r["filename"]: [tuple(c) for c in r["candidates"]] for r in map(json.loads, f)}


def top1(cands) -> str:
    return cands[0][0] if cands else ""


def naive_snap(text: str, lex: Lexicon) -> str:
    r = lex.resolve(text)
    return lex.display[r] if r is not None else text


def score(preds: dict, files: list[str], label: dict, world: Lexicon, lexicons: dict[str, Lexicon],
          n_boot: int = 1000) -> list[dict]:
    """Rows for one split: raw + naive_snap under each named lexicon."""
    gts = [label[f] for f in files]
    raw = [top1(preds.get(f, [])) for f in files]
    rows = [{"mode": "raw", "lexicon": "-", **report(per_item(raw, gts, world), n_boot=n_boot)}]
    for name, lex in lexicons.items():
        snapped = [naive_snap(t, lex) for t in raw]
        rows.append({"mode": "naive_snap", "lexicon": name, **report(per_item(snapped, gts, world), n_boot=n_boot)})
    return rows
