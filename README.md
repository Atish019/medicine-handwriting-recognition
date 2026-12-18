# Reading handwritten medicine names, safely

Each image is a crop of one handwritten medicine name from a prescription. The
system reads it, and it treats errors differently by their consequence:

* a misreading that matches **no** medicine is caught by a pharmacist
* a misreading that becomes a **different real medicine** can reach a patient

So the system is measured on danger as well as accuracy, and it answers
`UNSURE` when its reading is not trustworthy.

```bash
pip install -r requirements.txt
python predict.py --images <DIR> --lexicon <FILE> --out preds.csv
```

It writes `filename,prediction` for every image. The weights download from the
Hugging Face Hub on first run:
[`Atish020/trocr-large-rx-ft`](https://huggingface.co/Atish020/trocr-large-rx-ft)
and `microsoft/trocr-large-handwritten`. The lexicon is a `.txt` file with one
name per line, or a `.csv` file with a name column. A run over the 486 test
images takes about 2 minutes on a Kaggle T4 after download. CPU works too but is
much slower (not timed). Predictions for the test images: [`results/preds.csv`](results/preds.csv).

## What the system does

1. **Crop to the ink** (`src/data.py`): remove the empty margins of the 512×512 scan.
2. **Read it twice:** with TrOCR-large fine-tuned on the training split (beam
   search, 5 candidates), and with zero-shot TrOCR-large.
3. **Decide** (`src/postprocess.py`, `artifacts/snap_policy.json`):
   * answer `UNSURE` if the two readings disagree strongly or the fine-tuned
     model's confidence is low
   * otherwise prefer a candidate that is exactly a lexicon name
   * otherwise keep the reading as written

Why two readers: fine-tuning taught the model to write a *known* medicine when
it sees an unknown one. On held-out names, 23 of its 32 dangerous errors were
exactly a training name. The zero-shot reader does not do this, so a
disagreement between the two flags those cases.

## Results (validation)

Validation comes from the labelled training images: names seen in training but
new handwriting (`val_seen`, 414 images), and whole medicines held out
(`val_unseen`, 305 images). **The test labels were never read.**

* **DER** is the share of predictions that read as a different real medicine.
* **U** = accuracy − 5 · DER. The weight 5 was fixed before any tuning.

| | val_seen acc | val_seen DER | val_unseen acc | val_unseen DER | abstain (seen / unseen) | mean U |
|---|---|---|---|---|---|---|
| TrOCR-large zero-shot | – | – | 0.256 | 0.075 | 0 | – |
| TrOCR-large fine-tuned, raw | 0.783 | 0.072 | 0.472 | 0.105 | 0 / 0 | 0.18 |
| **+ abstain/snap policy (shipped)** | 0.70 | **0.036** | 0.30–0.34 | **0.043** | 22% / 57% | **0.31** |

* **What the policy trades.** It halves dangerous errors on both splits, in
  exchange for answering `UNSURE` on about a fifth of seen-name images and over
  half of unseen-name images.
* **The range 0.30–0.34** depends on whether the lexicon contains the
  held-out names.
* **How much to trust the numbers.** Every number has a 95% bootstrap interval
  in `results/`; with 300–400 images per split that is ±4–5 points. The
  checkpoint and the policy were both chosen on these val images, so the
  numbers are optimistic. Choosing the policy on half of val and scoring it on
  the other half gives U 0.285 vs 0.192 without the policy, so the gain holds
  up.

Models compared:

| | models |
|---|---|
| zero-shot | TrOCR base/large, Qwen2.5-VL-3B, Florence-2-large, CLIP nearest-neighbour |
| fine-tuned | TrOCR base, TrOCR large, Qwen2.5-VL-3B LoRA |

TrOCR-large fine-tuned wins on unseen accuracy (paired bootstrap vs base:
+3.6 to +15.1 points) and on DER. The reasoning and all tables are in
[`docs/MODEL_SELECTION.md`](docs/MODEL_SELECTION.md).

## Reinforcement learning (Task 2)

* **Environment and reward.** The environment and reward are in `src/rl/`;
  the reward uses the same outcome categories and danger weight as the
  evaluation.
* **Attacks.** Twelve output policies were scored against it
  (`results/adversarial_table.csv`). The first version could be beaten by
  *disguising* abstentions as misspellings; version 2 fixes that.
* **Is RL worth it?** Sampling 8 answers per image (`results/rl_evidence.json`)
  shows real headroom. For Qwen on unseen names: pass@8 0.42 vs greedy 0.26,
  84% of groups with mixed rewards, AUROC 0.79 for its own confidence.
* **Plan.** GRPO on Qwen2.5-VL-3B, with RL prompts drawn from medicines the
  SFT step never saw. Training was not run.
* **Docs:** [`docs/TASK2_REWARD_DESIGN.md`](docs/TASK2_REWARD_DESIGN.md) and
  [`docs/RL_PLAN.md`](docs/RL_PLAN.md).

Task 3 (a proposed agent evaluation task): [`docs/TASK3_PROPOSAL.md`](docs/TASK3_PROPOSAL.md).

## Reproducing

The dataset is not in this repo, and must not be redistributed. Place it as:

```
reports-01/Dataset/Train_Label.csv
reports-01/Dataset/Train_Set/
reports-01/Dataset/Test_Set_500/
```

GPU steps ran on Kaggle (Tesla T4, Python 3.13, torch 2.11, transformers
5.20.2). The notebooks are in `notebooks/`, in this order:

| notebook | does |
|---|---|
| `01-data-and-splits` | checks the data, runs tests |
| `02-zero-shot-sweep` | zero-shot comparison |
| `03-finetune-trocr` | fine-tunes TrOCR base and large (~25–30 min each, early-stopped) |
| `03b-finetune-qwen` | Qwen2.5-VL-3B LoRA (~2 h) |
| `04-rl-evidence` | 8 samples per image for the RL evidence |
| `05-predict-test` | `predict.py` in a fresh virtualenv on the test images |

Each notebook attaches the code (`src/`, `splits/`, `artifacts/`) and the
images as Kaggle datasets.

Local steps need CPU only and run on the notebooks' saved prediction files:

```bash
pip install -r requirements-dev.txt
pytest -q                                              # 36 tests
python -m src.splits  --labels reports-01/Dataset/Train_Label.csv --out splits/split_v1.csv
python -m src.lexicon --labels reports-01/Dataset/Train_Label.csv --out lexicon.txt
python -m src.rescore --preds <preds dir> --labels ... --split splits/split_v1.csv --out results/...
python -m src.postprocess --ft <ft preds prefix> --zs <zero-shot preds prefix> --labels ... --split ...
python -m src.rl.adversarial --ft ... --zs ... --labels ... --split ...
python -m src.rl.evidence --samples <samples dir> --labels ... --split ...
```

Each module's docstring has its full command line.

The split is deterministic (seed 42) and is committed as `splits/split_v1.csv`.
It holds filenames and split names only, no labels.

## Layout

```
predict.py              required CLI
src/data.py             crop, augmentation
src/lexicon.py          normalisation, "reads as" resolution
src/metrics.py          outcome categories, DER, utility, bootstrap CIs
src/splits.py           seen / unseen validation split
src/models/             TrOCR, Qwen2.5-VL, Florence-2, CLIP wrappers
src/train_trocr.py, src/train_qwen.py
src/postprocess.py      abstain / snap policy and its selection
src/inference.py        end-to-end inference used by predict.py
src/rl/                 reward, environment, attacks, RL evidence
artifacts/              model config and chosen policy
results/                every results table, test predictions
docs/                   model selection, reward design, RL plan, Task 3
```

## Limitations

* **Danger is judged against the dataset's 1,119 names.** A confident output
  of a well-known drug that is not in that list (zero-shot Qwen wrote
  "Tramadol" and "Lorazepam") counts as a safe miss, though a pharmacist would
  dispense it. A public drug register should be added to the lexicon.
* **The test set's seen/unseen mix is unknown.** It answered `UNSURE` on 34%
  of test images, between the seen (22%) and unseen (57%) rates, but the two
  splits are reported separately rather than blended.
* **The weight λ = 5 is a judgement.** A different cost of a dangerous error
  gives a different abstain threshold.
* **Exact-match accuracy counts "Tab. Napa" vs "Napa" as wrong.** This
  follows the labels as written.
