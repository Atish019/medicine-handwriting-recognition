"""Is there anything for RL to learn? Measured from k samples per image.

For each pool of images (val_seen, val_unseen, and a slice of the *train* images
the model was fine-tuned on) and each model, with k samples at temperature 1:

  greedy_acc      accuracy of the deterministic output (beam for TrOCR, greedy for Qwen)
  sample_acc      mean accuracy of a single sample (unbiased pass@1 of the sampler)
  pass_at_k       share of images where at least one of the k samples is correct
  mixed_frac      share of images whose k rewards are not all equal. GRPO normalises
                  rewards within each group, so only these images produce a gradient.
  any_dangerous   share of images with at least one dangerous sample (what the
                  danger penalty can push down)
  auroc_logprob   how well a sample's mean token log-prob separates correct from
                  wrong samples (0.5 = no idea): can the model know when to abstain?

Decision rule, fixed before looking: RL is worth trying if, on the pool RL would
train on, pass@k - greedy_acc >= 0.05 and mixed_frac >= 0.15.

On Kaggle (GPU):   collect(model, {"val_seen": paths, ...}, out_dir)
Locally (CPU):     python -m src.rl.evidence --samples kaggle_outputs/phase4_outputs/samples \
                       --labels reports-01/Dataset/Train_Label.csv --split splits/split_v1.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.lexicon import Lexicon
from src.rl.reward import REWARD, RewardConfig, classify

GAP_MIN, MIXED_MIN = 0.05, 0.15


def collect(model, pools: dict[str, list], out_dir: str | Path, k: int = 8, temperature: float = 1.0,
            batch_size: int = 4, load_fn=None, log=print) -> None:
    """Writes <out_dir>/<model.name>__<pool>.jsonl: filename, greedy [(text, score)], samples [(text, score)] * k."""
    from src.data import preprocess

    load_fn = load_fn or preprocess
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for pool, paths in pools.items():
        path = out_dir / f"{model.name}__{pool}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for i in range(0, len(paths), batch_size):
                chunk = paths[i:i + batch_size]
                imgs = [load_fn(p) for p in chunk]
                greedy = model.predict(imgs)
                samples = model.sample(imgs, k=k, temperature=temperature)
                for p, g, s in zip(chunk, greedy, samples, strict=True):
                    f.write(json.dumps({"filename": Path(p).name, "greedy": g[:1], "samples": s},
                                       ensure_ascii=False) + "\n")
                if (i // batch_size) % 25 == 0:
                    log(f"  {model.name}/{pool}: {i + len(chunk)}/{len(paths)}  e.g. {s[:3]}")
        log(f"-> {path}")


def auroc(scores: list[float], positive: list[bool]) -> float | None:
    """Probability that a random positive outscores a random negative (ties count half)."""
    pos = [s for s, y in zip(scores, positive) if y]
    neg = [s for s, y in zip(scores, positive) if not y]
    if not pos or not neg:
        return None
    ranked = sorted((s, y) for s, y in zip(scores, positive))
    rank_sum, i = 0.0, 0
    while i < len(ranked):  # average ranks over ties
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        avg = (i + 1 + j) / 2
        rank_sum += avg * sum(1 for _, y in ranked[i:j] if y)
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def analyze(records: list[dict], label: dict, world: Lexicon, cfg: RewardConfig = REWARD) -> dict:
    n = len(records)
    greedy_ok = sample_ok = passk = mixed = any_dang = all_ok = 0
    k = 0
    sc, ok = [], []
    reward_means = []
    for r in records:
        gt = label[r["filename"]]
        g = r["greedy"][0][0] if r["greedy"] else ""
        greedy_ok += classify(g, gt, world)[0] == "correct"
        cats = [classify(t, gt, world)[0] for t, _ in r["samples"]]
        rewards = [cfg.value(c) for c in cats]
        k = len(cats)
        sample_ok += cats.count("correct") / k
        passk += "correct" in cats
        all_ok += cats.count("correct") == k
        mixed += len(set(rewards)) > 1
        any_dang += "dangerous" in cats
        reward_means.append(sum(rewards) / k)
        for (t, s), c in zip(r["samples"], cats, strict=True):
            sc.append(s)
            ok.append(c == "correct")
    a = auroc(sc, ok)
    out = {"n": n, "k": k, "greedy_acc": greedy_ok / n, "sample_acc": sample_ok / n, "pass_at_k": passk / n,
           "mixed_frac": mixed / n, "all_correct_frac": all_ok / n, "any_dangerous": any_dang / n,
           "mean_reward": sum(reward_means) / n, "auroc_logprob": a}
    out["gap"] = out["pass_at_k"] - out["greedy_acc"]
    out["passes_rule"] = out["gap"] >= GAP_MIN and out["mixed_frac"] >= MIXED_MIN
    return {key: (round(v, 4) if isinstance(v, float) else v) for key, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True, help="dir of <model>__<pool>.jsonl from collect()")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", default="results/rl_evidence.json")
    args = ap.parse_args()

    from src.splits import read_labels

    rows = read_labels(args.labels)
    label = dict(rows)
    world = Lexicon(t for _, t in rows)
    result = {"decision_rule": f"pass@k - greedy_acc >= {GAP_MIN} and mixed_frac >= {MIXED_MIN} on the RL pool",
              "reward": "v2", "results": {}}
    for p in sorted(Path(args.samples).glob("*__*.jsonl")):
        model, pool = p.stem.split("__")
        recs = [json.loads(line) for line in open(p, encoding="utf-8")]
        result["results"].setdefault(model, {})[pool] = analyze(recs, label, world)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    for model, pools in result["results"].items():
        for pool, m in pools.items():
            print(f"{model:16s} {pool:12s} greedy {m['greedy_acc']:.3f}  sample {m['sample_acc']:.3f}  "
                  f"pass@{m['k']} {m['pass_at_k']:.3f}  gap {m['gap']:+.3f}  mixed {m['mixed_frac']:.3f}  "
                  f"any_dang {m['any_dangerous']:.3f}  auroc {m['auroc_logprob']}  rule {m['passes_rule']}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
