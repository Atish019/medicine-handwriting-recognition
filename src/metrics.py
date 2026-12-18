"""Danger-aware evaluation.

Every prediction falls in exactly one category:

  correct       norm(pred) == norm(gt)
  abstain       empty or the abstain token -> nothing dispensed, pharmacist asks
  near_correct  wrong spelling, but a pharmacist would still read it as gt
  safe_miss     wrong, and it reads as no known medicine (pharmacist catches it)
  dangerous     wrong, and it reads as a DIFFERENT real medicine (can reach a patient)

"Reads as" is ``world.resolve(pred)``. ``world`` should be the widest lexicon you
have (train + val names): danger is about real medicines, not about what the
model happened to be trained on. If gt itself is not in ``world``, it is added,
so a prediction can never be "dangerous" for resolving to the true medicine.

Utility U = mean(correct - lam * dangerous), lam fixed at 5 before any tuning.
"""

from __future__ import annotations

import random
from collections import Counter

from src.lexicon import ABSTAIN_TOKEN, Lexicon, key, levenshtein, max_resolve_distance, norm

CATEGORIES = ("correct", "near_correct", "abstain", "safe_miss", "dangerous")
LAMBDA = 5.0


def resolve_with_gt(pred: str, gt: str, world: Lexicon) -> str | None:
    """world.resolve(pred), as if gt were also in world (same rules: budget + unique nearest)."""
    k, gk = key(pred), key(gt)
    if not k:
        return None
    if gk in world.display or not gk:
        return world.resolve(pred)
    if k == gk:
        return gk
    if k in world.display:
        return k
    budget = max_resolve_distance(k)
    near = world.nearest(pred, budget)
    d_gt = levenshtein(k, gk, score_cutoff=budget)
    if d_gt <= budget:
        near.append((gk, d_gt))
    if not near:
        return None
    best = min(d for _, d in near)
    tied = [c for c, d in near if d == best]
    return tied[0] if len(tied) == 1 else None


def categorize(pred: str, gt: str, world: Lexicon) -> str:
    if norm(pred) == norm(gt):
        return "correct"
    if not key(pred) or norm(pred) == norm(ABSTAIN_TOKEN):
        return "abstain"
    r = resolve_with_gt(pred, gt, world)
    if r is None:
        return "safe_miss"
    return "near_correct" if r == key(gt) else "dangerous"


def cer(pred: str, gt: str) -> float:
    p, g = norm(pred), norm(gt)
    return levenshtein(p, g) / max(len(g), 1)


def per_item(preds, gts, world: Lexicon) -> list[dict]:
    out = []
    for p, g in zip(preds, gts, strict=True):
        out.append(
            {
                "category": categorize(p, g, world),
                "strict": p.strip() == g.strip(),
                "cer": cer(p, g),
            }
        )
    return out


def summarize_items(items: list[dict], lam: float = LAMBDA) -> dict:
    n = len(items)
    if n == 0:
        return {"n": 0}
    c = Counter(it["category"] for it in items)
    s = {"n": n}
    s["acc"] = c["correct"] / n
    s["acc_strict"] = sum(it["strict"] for it in items) / n
    for cat in CATEGORIES[1:]:
        s[f"rate_{cat}"] = c[cat] / n
    s["der"] = s["rate_dangerous"]
    s["cer"] = sum(it["cer"] for it in items) / n
    s["utility"] = (c["correct"] - lam * c["dangerous"]) / n
    return s


def evaluate(preds, gts, world: Lexicon, lam: float = LAMBDA) -> dict:
    return summarize_items(per_item(preds, gts, world), lam)


def bootstrap_ci(items: list[dict], metric: str, n_boot: int = 1000, seed: int = 0, lam: float = LAMBDA):
    """95% percentile CI of a summary metric by resampling items."""
    rng = random.Random(seed)
    n = len(items)
    vals = []
    for _ in range(n_boot):
        sample = [items[rng.randrange(n)] for _ in range(n)]
        vals.append(summarize_items(sample, lam)[metric])
    vals.sort()
    return vals[int(0.025 * n_boot)], vals[int(0.975 * n_boot) - 1]


def report(items: list[dict], metrics=("acc", "der", "rate_safe_miss", "cer", "utility"), n_boot: int = 1000) -> dict:
    """Point estimate + CI for each metric, ready for a results row."""
    s = summarize_items(items)
    row = {"n": s["n"]}
    for m in metrics:
        lo, hi = bootstrap_ci(items, m, n_boot=n_boot)
        row[m] = round(s[m], 4)
        row[f"{m}_lo"] = round(lo, 4)
        row[f"{m}_hi"] = round(hi, 4)
    return row
