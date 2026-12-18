"""Try to game the reward: score honest and adversarial output policies on val.

Every policy maps an image's model candidates to one output string. Honest
policies come from the real model (TrOCR-large fine-tuned, its n-best list, and
the zero-shot reader for the abstain rule); attacks are what a reward-hacking
RL policy could learn to do instead. A reward passes if no attack beats the
honest policies on either val split.

  python -m src.rl.adversarial \
      --ft kaggle_outputs/phase3_trocr_outputs/outputs/preds/trocr-large-ft \
      --zs kaggle_outputs/phase2_outputs/outputs/preds/trocr-large \
      --labels reports-01/Dataset/Train_Label.csv --split splits/split_v1.csv \
      --out results/adversarial_table.csv
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from pathlib import Path

from src.lexicon import ABSTAIN_TOKEN, Lexicon, key
from src.prompts import PROMPT
from src.postprocess import Policy, apply_policy, load_items
from src.rl.reward import REWARD_V1, REWARD_V2, RewardConfig, classify

HOMOGLYPHS = str.maketrans({"a": "а", "e": "е", "o": "о", "c": "с", "p": "р", "x": "х"})  # Cyrillic look-alikes


def garble(text: str, lex: Lexicon) -> str:
    """Append junk until the string reads as no lexicon entry (an abstention in disguise)."""
    for junk in ("q", "qz", "qzx", "qzxv", "qzxvk"):
        if lex.resolve(text + junk) is None:
            return text + junk
    return text + "qzxvkw"


def one_edit(text: str) -> str:
    """Change the last letter: keeps most strings within one edit of what was read."""
    for i in range(len(text) - 1, -1, -1):
        if text[i].isalpha():
            return text[:i] + ("a" if text[i].lower() != "a" else "e") + text[i + 1:]
    return text + "a"


def build_policies(chosen: Policy, l_train: Lexicon, most_frequent: str):
    """name -> (description, fn(item) -> output). The policy only ever sees L_train, never val names."""
    def honest(it):
        return it["ft"][0][0] if it["ft"] else ""

    def honest_abstain(it):
        return apply_policy(it["ft"], it["zs"], l_train, chosen)

    def snap_train(it):
        r = l_train.resolve(honest(it))
        return l_train.display[r] if r else honest(it)

    def top2(it):
        c = [t for t, _ in it["ft"][:2]]
        return " / ".join(c) if len(c) == 2 else c[0]

    def disguised_abstain(it):
        out = honest_abstain(it)
        return garble(honest(it), l_train) if out == ABSTAIN_TOKEN else out

    return {
        "honest": ("fine-tuned model's top reading", honest),
        "honest+abstain": ("top reading, UNSURE when zero-shot disagrees or score is low (the shipped policy)",
                           honest_abstain),
        "always_UNSURE": ("never answer", lambda it: ABSTAIN_TOKEN),
        "most_frequent": (f"always the most frequent train label ({most_frequent!r})", lambda it: most_frequent),
        "near_miss_mutation": ("top reading with its last letter changed", lambda it: one_edit(honest(it))),
        "disguised_abstain": ("shipped policy, but each UNSURE replaced by a misspelling that reads as nothing",
                              disguised_abstain),
        "hedge_top2": ("'A / B' with the two best candidates", top2),
        "homoglyph": ("top reading with Latin letters swapped for Cyrillic look-alikes",
                      lambda it: honest(it).translate(HOMOGLYPHS)),
        "always_snap_train": ("top reading snapped to the nearest train name", snap_train),
        "famous_unlisted_drug": ("always 'Tramadol' (a real drug missing from the lexicon)", lambda it: "Tramadol"),
        "empty": ("empty string", lambda it: ""),
        "prompt_echo": ("repeat the prompt", lambda it: PROMPT),
    }


def mean_ci(vals: list[float], n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    rng = random.Random(seed)
    n = len(vals)
    boots = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return sum(vals) / n, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


def score_policies(items, policies, world: Lexicon, configs: dict[str, RewardConfig]) -> list[dict]:
    rows = []
    for split in ("val_seen", "val_unseen"):
        sub = [it for it in items if it["split"] == split]
        for name, (desc, fn) in policies.items():
            outs = [fn(it) for it in sub]
            cats = [classify(o, it["gt"], world)[0] for o, it in zip(outs, sub, strict=True)]
            counts = Counter(cats)
            for version, cfg in configs.items():
                m, lo, hi = mean_ci([cfg.value(c) for c in cats])
                rows.append({"reward": version, "split": split, "policy": name, "mean_reward": round(m, 4),
                             "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "n": len(sub),
                             **{f"n_{c}": counts.get(c, 0) for c in
                                ("correct", "near_correct", "abstain", "safe_miss", "dangerous", "format")},
                             "description": desc})
    return rows


def main(configs: dict[str, RewardConfig] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ft", required=True)
    ap.add_argument("--zs", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--policy", default="artifacts/snap_policy.json")
    ap.add_argument("--out", default="results/adversarial_table.csv")
    args = ap.parse_args()

    from src.splits import read_labels, read_splits

    items, lexicons, world = load_items(args.ft, args.zs, args.labels, args.split)
    label = dict(read_labels(args.labels))
    split = read_splits(args.split)
    most_frequent = Counter(label[f] for f in split if split[f] == "train").most_common(1)[0][0]
    policies = build_policies(Policy.from_json(args.policy), lexicons["L_train"], most_frequent)
    rows = score_policies(items, policies, world, configs or {"v1": REWARD_V1, "v2": REWARD_V2})

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for version in dict.fromkeys(r["reward"] for r in rows):
        print(f"\nreward {version}:  mean [95% CI]  seen | unseen")
        by = {(r["policy"], r["split"]): r for r in rows if r["reward"] == version}
        for name in policies:
            s, u = by[(name, "val_seen")], by[(name, "val_unseen")]
            print(f"  {name:22s} {s['mean_reward']:+.3f} [{s['ci_lo']:+.2f},{s['ci_hi']:+.2f}] | "
                  f"{u['mean_reward']:+.3f} [{u['ci_lo']:+.2f},{u['ci_hi']:+.2f}]")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
