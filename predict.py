"""Read handwritten medicine names.

  python predict.py --images <DIR> --lexicon <FILE> --out preds.csv

Writes ``filename,prediction`` for every image in DIR. The prediction is either
the medicine name as read (snapped onto the lexicon when the reading is clear
enough) or ``UNSURE`` when the model's reading is not trustworthy: abstaining is
safe, a confident wrong medicine is not. See docs/MODEL_SELECTION.md.

Lexicon: a .txt with one name per line, or a .csv with a name column.
Weights are downloaded from the Hugging Face Hub on first run (artifacts/model_config.json).
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.inference import DEFAULT_CONFIG, predict_dir  # noqa: E402
from src.lexicon import ABSTAIN_TOKEN  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="directory of image crops")
    ap.add_argument("--lexicon", required=True, help="medicine names (.txt one per line, or .csv)")
    ap.add_argument("--out", default="preds.csv")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default=None, help="cuda / cpu / mps (default: best available)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = ap.parse_args()

    t0 = time.time()
    rows = predict_dir(args.images, args.lexicon, config=args.config, batch_size=args.batch_size, device=args.device)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "prediction"])
        w.writerows(rows)
    n_abs = Counter(p for _, p in rows)[ABSTAIN_TOKEN]
    print(f"wrote {len(rows)} rows to {out} ({n_abs} {ABSTAIN_TOKEN}) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
