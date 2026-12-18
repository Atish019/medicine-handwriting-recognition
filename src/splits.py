"""Deterministic train / val_seen / val_unseen split.

* val_unseen: every image of a held-out set of *base medicines* (grouped split).
  Measures what matters most: reading names the model never saw in training.
* val_seen:   random images whose base medicine still has >=1 image in train.
* train:      everything else.

Grouping is by ``base(label)`` so that "Clavusef 500" and "clavusef" can never
sit on opposite sides of the split. The output file holds only filenames and
split names (no label text), so it is safe to commit.

Test labels are never read here or anywhere else in the project.
"""

from __future__ import annotations

import argparse
import csv
import random
import re
from collections import Counter
from pathlib import Path

from src.lexicon import key, norm

_DOSE = re.compile(r"^\(?\d+([.,/]\d+)*\s*(mg|ml|mcg|g|gm|iu|%)?\)?$")
_FORM = {"tab", "tabs", "tablet", "cap", "caps", "capsule", "syp", "syr", "syrup", "inj", "injection"}
_PUNCT = ".,:;"

SPLIT_VERSION = "v1"
DEFAULTS = dict(seed=42, unseen_group_frac=0.12, max_unseen_group_size=20, seen_val_frac=0.10)


def base(label: str) -> str:
    """Base-medicine group id: first meaningful token after dropping dose/form tokens.

    Deliberately coarse ("Calboral DX" -> "calboral"): a coarser group makes the
    unseen split stricter, never leakier.
    """
    toks = [t.strip(_PUNCT) for t in norm(label).split(" ")]
    toks = [t for t in toks if t]
    # "Tab. Algin" must group with "Algin" (else the name leaks across the split)
    kept = [t for t in toks if not _DOSE.match(t) and t not in _FORM]
    if not kept:
        return key(label)
    first = key(kept[0])
    return first if len(first) >= 3 else key(" ".join(kept))


def read_labels(path: str | Path) -> list[tuple[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [(r["Images"], r["Text"]) for r in csv.DictReader(f)]


def make_splits(rows, seed=42, unseen_group_frac=0.12, max_unseen_group_size=20, seen_val_frac=0.10):
    """Return {filename: split}. Pure function of (rows, params)."""
    rng = random.Random(seed)
    group_of = {fn: base(t) for fn, t in rows}
    size = Counter(group_of.values())

    # 1) grouped hold-out. Very frequent groups ("tablet", "napa") are excluded from
    #    the pool: one of them would dominate val_unseen, and a name seen 100x in
    #    the wild is exactly the kind that will be in any training set.
    pool = sorted(g for g, n in size.items() if n <= max_unseen_group_size)
    rng.shuffle(pool)
    unseen_groups = set(pool[: round(unseen_group_frac * len(size))])

    split = {}
    for fn, _ in rows:
        if group_of[fn] in unseen_groups:
            split[fn] = "val_unseen"

    # 2) random seen-val from the rest, keeping >=1 train image per group
    rest = sorted(fn for fn, _ in rows if fn not in split)
    rng.shuffle(rest)
    in_train = Counter(group_of[fn] for fn in rest)
    target = round(seen_val_frac * len(rest))
    n_seen = 0
    for fn in rest:
        g = group_of[fn]
        if n_seen < target and in_train[g] > 1:
            split[fn] = "val_seen"
            in_train[g] -= 1
            n_seen += 1
        else:
            split[fn] = "train"
    return split


def write_splits(split: dict[str, str], out: str | Path) -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "split"])
        for fn in sorted(split):
            w.writerow([fn, split[fn]])


def read_splits(path: str | Path) -> dict[str, str]:
    with open(path, newline="", encoding="utf-8") as f:
        return {r["filename"]: r["split"] for r in csv.DictReader(f)}


def describe(rows, split) -> str:
    group_of = {fn: base(t) for fn, t in rows}
    lines = []
    train_groups = {group_of[fn] for fn, s in split.items() if s == "train"}
    for s in ("train", "val_seen", "val_unseen"):
        fns = [fn for fn, v in split.items() if v == s]
        groups = {group_of[fn] for fn in fns}
        lines.append(f"{s:11s} images={len(fns):5d} groups={len(groups):5d}")
    leak = {group_of[fn] for fn, s in split.items() if s == "val_unseen"} & train_groups
    orphan = {group_of[fn] for fn, s in split.items() if s == "val_seen"} - train_groups
    lines.append(f"unseen groups also in train (must be 0): {len(leak)}")
    lines.append(f"val_seen groups missing from train (must be 0): {len(orphan)}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True, help="Train_Label.csv")
    ap.add_argument("--out", default=f"splits/split_{SPLIT_VERSION}.csv")
    args = ap.parse_args()
    rows = read_labels(args.labels)
    split = make_splits(rows, **DEFAULTS)
    write_splits(split, args.out)
    print(describe(rows, split))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
