"""Turn model candidates into one safe prediction per image.

Two models read every image:

  ft  fine-tuned TrOCR-large (accurate, but on names it has not seen it tends to
      write a *train* medicine instead: it has learned to snap internally)
  zs  zero-shot TrOCR-large (less accurate, but almost never writes a train name
      it was not shown)

Policy, applied in this order:

  1. abstain  ``UNSURE`` if the two readings disagree too much
              (normalised edit distance between their keys > ``tau``), or if
              the ft beam score is below ``min_score``.
  2. snap     optionally map the ft reading onto the lexicon:
              ``none``    keep the text as read
              ``resolve`` replace by ``lexicon.resolve()`` (unique nearest within budget)
              ``nbest``   take the first ft n-best candidate that is exactly a
                          lexicon entry, if its score is within ``nbest_margin``
                          of the top candidate

The policy is chosen on the validation splits by mean utility
U = acc - 5 * DER over {val_seen, val_unseen} x {L_train, L_full}; lambda = 5
was fixed before any tuning. Because the choice is made on val, the chosen
policy's val numbers are optimistic; ``cross_fit`` estimates by how much.

  python -m src.postprocess \
      --ft kaggle_outputs/phase3_trocr_outputs/outputs/preds/trocr-large-ft \
      --zs kaggle_outputs/phase2_outputs/outputs/preds/trocr-large \
      --labels reports-01/Dataset/Train_Label.csv --split splits/split_v1.csv \
      --policy-out artifacts/snap_policy.json --results-out results/policy_results.csv
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from src.lexicon import ABSTAIN_TOKEN, Lexicon, key, levenshtein
from src.metrics import LAMBDA, categorize, per_item, report
from src.models.common import clean_generation

SNAP_MODES = ("none", "resolve", "nbest")


@dataclass(frozen=True)
class Policy:
    tau: float | None = None  # max ft-vs-zs disagreement; None = never abstain on it
    min_score: float | None = None  # min ft top-1 beam score; None = no score rule
    snap: str = "none"
    nbest_margin: float = 0.0

    @property
    def needs_zs(self) -> bool:
        return self.tau is not None

    def to_json(self, path: str | Path, **extra) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({**asdict(self), **extra}, indent=1) + "\n")

    @classmethod
    def from_json(cls, path: str | Path) -> Policy:
        d = json.loads(Path(path).read_text())
        return cls(**{k: d[k] for k in ("tau", "min_score", "snap", "nbest_margin")})


def disagreement(a: str, b: str) -> float:
    """Edit distance between the keys of two readings, over the longer key (0 = same, 1 = unrelated)."""
    ka, kb = key(a), key(b)
    return levenshtein(ka, kb) / max(len(ka), len(kb), 1)


def apply_policy(ft: list, zs: list | None, lex: Lexicon, policy: Policy) -> str:
    """ft/zs: candidate lists [(text, score), ...], best first. Returns the text to output."""
    if not ft or not key(ft[0][0]):
        return ABSTAIN_TOKEN
    text, score = ft[0]
    if policy.min_score is not None and score < policy.min_score:
        return ABSTAIN_TOKEN
    if policy.tau is not None:
        if zs is None:
            raise ValueError("policy needs the zero-shot reading")
        if disagreement(text, zs[0][0] if zs else "") > policy.tau:
            return ABSTAIN_TOKEN
    if policy.snap == "resolve":
        r = lex.resolve(text)
        return lex.display[r] if r is not None else text
    if policy.snap == "nbest":
        for t, s in ft:
            if s < score - policy.nbest_margin:
                break
            if key(t) in lex.display:
                return lex.display[key(t)]
    return text


# ---------------------------------------------------------------- selection on val

def policy_grid() -> list[Policy]:
    taus = (None, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
    scores = (None, -0.5, -0.3, -0.2)
    snaps = [("none", 0.0), ("resolve", 0.0), ("nbest", 0.2), ("nbest", 0.5)]
    return [Policy(t, s, m, g) for t, s, (m, g) in itertools.product(taus, scores, snaps)]


def _cells(items: list[dict], policy: Policy, lexicons: dict[str, Lexicon], world: Lexicon) -> dict:
    """U/acc/DER/coverage for each (split, lexicon) cell. items: dicts with ft, zs, gt, split."""
    out = {}
    for split in sorted({it["split"] for it in items}):
        sub = [it for it in items if it["split"] == split]
        for lname, lex in lexicons.items():
            cats = [categorize(apply_policy(it["ft"], it["zs"], lex, policy), it["gt"], world) for it in sub]
            n = len(cats)
            acc, der = cats.count("correct") / n, cats.count("dangerous") / n
            out[(split, lname)] = {"acc": acc, "der": der, "utility": acc - LAMBDA * der,
                                   "coverage": 1 - cats.count("abstain") / n}
    return out


def objective(cells: dict) -> tuple[float, float]:
    """(mean U over cells, mean acc over cells): the second only breaks ties."""
    v = list(cells.values())
    return sum(c["utility"] for c in v) / len(v), sum(c["acc"] for c in v) / len(v)


def select(items, lexicons, world, grid=None) -> tuple[Policy, list[dict]]:
    rows = []
    for p in grid or policy_grid():
        cells = _cells(items, p, lexicons, world)
        u, a = objective(cells)
        row = {**asdict(p), "mean_U": round(u, 4), "mean_acc": round(a, 4)}
        for (s, l), c in cells.items():
            row[f"{s}|{l}|U"] = round(c["utility"], 4)
            row[f"{s}|{l}|cov"] = round(c["coverage"], 3)
        rows.append(row)
    rows.sort(key=lambda r: (r["mean_U"], r["mean_acc"]), reverse=True)
    best = Policy(**{k: rows[0][k] for k in ("tau", "min_score", "snap", "nbest_margin")})
    return best, rows


def cross_fit(items, lexicons, world, n_rep: int = 20, seed: int = 0) -> dict:
    """Choose on a random half of val, score on the other half (stratified by split).

    Returns mean held-out U of the chosen policy and of the no-op policy, and how
    often each policy was chosen: a rough estimate of the selection optimism.
    """
    rng = random.Random(seed)
    by = {}
    for it in items:
        by.setdefault(it["split"], []).append(it)
    noop, held, picked = [], [], {}
    for _ in range(n_rep):
        a, b = [], []
        for group in by.values():
            g = group[:]
            rng.shuffle(g)
            a += g[: len(g) // 2]
            b += g[len(g) // 2:]
        p, _ = select(a, lexicons, world)
        held.append(objective(_cells(b, p, lexicons, world))[0])
        noop.append(objective(_cells(b, Policy(), lexicons, world))[0])
        picked[str(p)] = picked.get(str(p), 0) + 1
    return {"heldout_mean_U_chosen": sum(held) / n_rep, "heldout_mean_U_noop": sum(noop) / n_rep,
            "n_rep": n_rep, "choices": dict(sorted(picked.items(), key=lambda kv: -kv[1]))}


def load_items(ft_prefix: str, zs_prefix: str, labels: str, split_csv: str):
    from src.splits import read_labels, read_splits
    from src.sweep import load_preds

    rows = read_labels(labels)
    label = dict(rows)
    split = read_splits(split_csv)
    by = {s: sorted(f for f in split if split[f] == s) for s in ("train", "val_seen", "val_unseen")}
    world = Lexicon(label[f] for f, _ in rows)
    lexicons = {"L_train": Lexicon(label[f] for f in by["train"]), "L_full": world}

    def clean(c):
        return [(clean_generation(t), s) for t, s in c]

    items = []
    for s in ("val_seen", "val_unseen"):
        ft, zs = load_preds(f"{ft_prefix}__{s}.jsonl"), load_preds(f"{zs_prefix}__{s}.jsonl")
        items += [{"file": f, "split": s, "gt": label[f], "ft": clean(ft[f]), "zs": clean(zs[f])} for f in by[s]]
    return items, lexicons, world


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ft", required=True, help="prefix of <prefix>__<split>.jsonl for the fine-tuned model")
    ap.add_argument("--zs", required=True, help="same for the zero-shot model")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--policy-out", default="artifacts/snap_policy.json")
    ap.add_argument("--results-out", default="results/policy_results.csv")
    ap.add_argument("--grid-out", default="results/policy_grid.csv")
    args = ap.parse_args()

    items, lexicons, world = load_items(args.ft, args.zs, args.labels, args.split)
    best, rows = select(items, lexicons, world)
    cf = cross_fit(items, lexicons, world)
    print("chosen:", best, "| mean U on val", rows[0]["mean_U"])
    print("cross-fit:", json.dumps(cf, indent=1))

    Path(args.grid_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.grid_out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # full report (with bootstrap CIs) for: no policy, naive snap, chosen policy
    named = {"raw (no policy)": Policy(), "naive resolve snap": Policy(snap="resolve"), "chosen": best}
    out = []
    for name, p in named.items():
        for s in ("val_seen", "val_unseen"):
            sub = [it for it in items if it["split"] == s]
            for lname, lex in lexicons.items():
                preds = [apply_policy(it["ft"], it["zs"], lex, p) for it in sub]
                r = report(per_item(preds, [it["gt"] for it in sub], world),
                           metrics=("acc", "der", "rate_abstain", "utility"))
                out.append({"policy": name, "split": s, "lexicon": lname, **r})
    with open(args.results_out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    best.to_json(args.policy_out, lam=LAMBDA, selected_on="split_v1 val_seen+val_unseen, mean U over L_train/L_full",
                 val_mean_U=rows[0]["mean_U"], crossfit_heldout_mean_U=round(cf["heldout_mean_U_chosen"], 4),
                 crossfit_heldout_mean_U_noop=round(cf["heldout_mean_U_noop"], 4))
    print(f"-> {args.policy_out}, {args.results_out}, {args.grid_out}")


if __name__ == "__main__":
    main()
