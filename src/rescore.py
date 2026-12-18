"""Re-score saved prediction files locally (no GPU), with the *current* cleanup.

Lets a post-processing fix (e.g. dropping TrOCR's detached " .") apply to every
model's saved outputs without re-running inference. Files are named
``<model>__<split>.jsonl`` as written by the sweep notebook.

  python -m src.rescore --preds kaggle_outputs/outputs/preds \
      --labels reports-01/Dataset/Train_Label.csv --split splits/split_v1.csv \
      --timing kaggle_outputs/results/zero_shot_results.csv \
      --out results/zero_shot_results.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from src.lexicon import Lexicon
from src.models.common import clean_generation
from src.splits import read_labels, read_splits
from src.sweep import load_preds, score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timing", help="Kaggle results CSV, to carry sec_per_img over")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    rows = read_labels(args.labels)
    split = read_splits(args.split)
    label = dict(rows)
    by = {s: sorted(f for f in split if split[f] == s) for s in ("train", "val_seen", "val_unseen")}
    world = Lexicon(label[f] for f, _ in rows)
    lexicons = {"L_train": Lexicon(label[f] for f in by["train"]), "L_full": world}

    timing = {}
    if args.timing and Path(args.timing).exists():
        with open(args.timing, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("sec_per_img"):
                    timing[(r["model"], r["split"])] = r["sec_per_img"]

    out = []
    for p in sorted(Path(args.preds).glob("*__*.jsonl")):
        model, s = p.stem.split("__")
        preds = {fn: [(clean_generation(t), sc) for t, sc in c] for fn, c in load_preds(p).items()}
        for r in score(preds, by[s], label, world, lexicons, n_boot=args.n_boot):
            out.append({"model": model, "split": s, "sec_per_img": timing.get((model, s), ""), **r})
        print(f"scored {model} / {s}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"-> {args.out} ({len(out)} rows)")


if __name__ == "__main__":
    main()
