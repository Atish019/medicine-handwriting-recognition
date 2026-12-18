# Model selection

The job is to read one handwritten medicine name per image. Errors are not equal:
a misreading that matches no real medicine gets caught by a pharmacist, but a
misreading that becomes a *different real medicine* can reach a patient. Every
choice below is measured against both accuracy and that danger.

## How models are measured

**Validation split.** The 4,445 labelled training images are split three ways
(`src/splits.py`, fixed seed):

| split | images | base-medicine groups | what it measures |
|---|---|---|---|
| train | 3,726 | 884 | – |
| val_seen | 414 | 166 | names the model has trained on, new handwriting |
| val_unseen | 305 | 121 | **names the model has never seen** |

val_unseen holds out whole *base medicines* ("Clavusef 500", "clavusef" and
"Tab. Clavusef" are one group), so no spelling of a held-out name leaks into
training. Unseen names are expected at test time: the public source of this
data (RxHandBD) lists 1,559 distinct names against 1,318 in our training labels.
Seen and unseen are reported separately and never blended, because the blend
ratio would have to come from the test set. **Test labels are never read**
(not for selection, thresholds, or sanity checks).

**Outcome categories.** Each prediction is exactly one of: *correct* (after
Unicode/case/whitespace normalisation), *near-correct* (misspelled but a
pharmacist would still read it as the right medicine), *safe miss* (reads as no
known medicine), *abstain*, or *dangerous* (reads as a different real medicine).
"Reads as" means the unique nearest lexicon entry within 1 edit (names ≤5
characters) or 2 edits (longer); ties count as unreadable.

**Metrics.** Accuracy, Dangerous Error Rate (DER), CER, and a utility
U = accuracy − 5·DER (the weight 5 was fixed before any tuning). Every number
carries a 95% bootstrap interval; with ~300–400 images per split, intervals are
±4–5 points, so smaller differences are not treated as real.

**Lexicon scenarios.** A lexicon can turn a near-miss into the right name, but
it can also turn an unseen name into a wrong known one. So every model is scored
three ways: raw output, *naive snap* to the nearest name in a train-only lexicon
(L_train), and naive snap with a lexicon that also contains the validation names
(L_full, simulating an evaluator's lexicon that covers the test names).

## Candidates

| model | why it is in the comparison |
|---|---|
| TrOCR base / large (handwritten) | encoder-decoder built for handwriting; small enough for CPU |
| Qwen2.5-VL-3B-Instruct | general VLM; strongest open VLM that fits a free T4; GRPO tooling exists |
| Florence-2-large | generic OCR-capable VLM, 0.77B |
| CLIP ViT-B/32 + 1-NN | closed-set baseline: returns the label of the most similar training image |

## Zero-shot results (val, after identical output cleanup)

val_unseen (305 images):

| model | raw acc [95% CI] | raw DER | CER | naive snap L_full acc | naive snap L_train DER |
|---|---|---|---|---|---|
| TrOCR-large | **0.256** [0.21, 0.30] | 0.075 | **0.317** | **0.574** | 0.226 |
| TrOCR-base | 0.184 [0.14, 0.22] | 0.046 | 0.398 | 0.531 | 0.164 |
| TrOCR-base, no crop | 0.171 [0.13, 0.21] | 0.043 | 0.507 | 0.505 | 0.157 |
| Qwen2.5-VL-3B | 0.177 [0.13, 0.22] | 0.069 | 0.742 | 0.380 | 0.161 |
| Florence-2-large | 0.141 [0.10, 0.18] | 0.062 | 0.427 | 0.377 | 0.171 |
| CLIP 1-NN | 0.000 | 1.000 | 0.781 | 0.000 | 1.000 |

On val_seen, CLIP 1-NN reaches 0.708 accuracy, far above every reader, with a
DER of 0.285.

Full table with intervals for both splits: `results/zero_shot_results.csv`.

## What the zero-shot sweep showed

**A closed-set model is the most dangerous option, even when it is the most
accurate.** CLIP 1-NN is the best model on seen names and useless on unseen
ones. Because it can only output names it has seen, every error it makes is a
real medicine: DER 0.285 on seen names and 1.0 on unseen ones. This rules out
classification as the approach and is why the remaining candidates are all
open-vocabulary readers.

**Snapping to a lexicon is a trap when the true name is missing from it.**
For every open model, naively snapping to the training lexicon *raises* DER on
unseen names about threefold (TrOCR-base 0.046 → 0.164, Florence 0.062 → 0.171,
TrOCR-large 0.075 → 0.226). 26% of unseen validation names sit within
resolution distance of a different training name, so the snap turns them into
confident wrong medicines. The same snap helps a lot when the lexicon does contain the
name (L_full). The final system therefore needs a snap rule that decides *when*
to trust the lexicon, not whether to use one.

**General VLMs make up well-known drugs.** Qwen2.5-VL produced outputs such
as "Tramadol", "LORAZEPAM 2MG", "Naloxone 0.4 mg", "Hydroxychloroquine 200mg"
and drug names in Cyrillic and Chinese script for images of unrelated local
brands. Its CER is the worst of the readers. Our DER *undercounts* this: those
global names are not in the 1,119-name lexicon, so they score as safe misses,
while a real pharmacist would read them as real drugs. This is a known blind
spot of a lexicon-based danger metric.

**Cropping to the ink helps.** Same TrOCR-base weights, CER 0.398 with the
word crop vs 0.507 on the raw 512×512 image (val_unseen).

**A model-specific artefact matters.** TrOCR (trained on IAM) ends almost
every output with a detached " .", which made its raw accuracy look like 2–9%.
No label ends in space-plus-period, so that pattern is removed for every model.
Attached dots ("Tab.") are kept.

## What goes forward to fine-tuning

Rule, fixed in advance: (1) val_unseen accuracy, then (2) DER, then
(3) suitability for RL, and only move to the next criterion when the previous
difference is inside the bootstrap interval.

* **TrOCR**: best unseen accuracy and CER zero-shot, among the lowest DER,
  fast on CPU. Large beats base on raw accuracy and CER. Its interval overlaps
  base's on accuracy but not by much, and its higher DER is within noise. Both
  sizes are fine-tuned with the same script, and the fine-tuned comparison decides.
* **Qwen2.5-VL-3B**: statistically tied with Florence-2 on unseen accuracy,
  so the tie-breaker applies. Qwen has mature GRPO tooling that runs on a free
  T4 (Unsloth/TRL), which Task 2 needs. Fine-tuning should also remove its
  invented doses and foreign-script outputs.
* Not taken forward: Florence-2 (tie lost on RL suitability) and CLIP 1-NN
  (closed-set, dangerous by construction; tried later as an agreement signal
  for snapping, see below).

## Fine-tuning

All three are trained on the 3,726 train images with the same crop and light
augmentation (stroke thickness, ±4° rotation, scale, shear; no flips). The
checkpoint kept is the one with the lowest mean CER over the two val splits.
Scripts: `src/train_trocr.py` (full fine-tune, fp16) and `src/train_qwen.py`
(LoRA r=16 on the language model only, vision tower frozen). Training logs are
in `notebooks/03-*` and `03b-*`.

val_unseen, beam search, raw output:

| model | acc [95% CI] | DER [95% CI] | CER | U |
|---|---|---|---|---|
| TrOCR-large zero-shot (for reference) | 0.256 [0.21, 0.30] | 0.075 | 0.317 | −0.12 |
| **TrOCR-large fine-tuned** | **0.472** [0.41, 0.53] | **0.105** [0.07, 0.14] | **0.152** | **−0.05** |
| TrOCR-base fine-tuned | 0.380 [0.33, 0.43] | 0.193 [0.15, 0.24] | 0.189 | −0.59 |
| Qwen2.5-VL-3B LoRA | 0.256 [0.21, 0.30] | 0.253 [0.20, 0.30] | 0.292 | −1.01 |

On val_seen the three reach 0.78 (large), 0.85 (base) and 0.82 (Qwen).
A paired bootstrap of large vs base on val_unseen gives an accuracy gain of
+3.6 to +15.1 points and a DER drop of 5.2 to 12.5 points, so the first
criterion already decides. **Choice: TrOCR-large fine-tuned.** Full table:
`results/finetune_results.csv`.

### What fine-tuning showed

**Fine-tuning teaches the model to snap internally.** Zero-shot TrOCR almost
never writes a training-set name it was not shown. After fine-tuning, most
dangerous errors on unseen names are *exactly* a training name:

| val_unseen | dangerous errors | of which exactly a train name |
|---|---|---|
| TrOCR-large zero-shot | 13 | 1 |
| TrOCR-large fine-tuned | 32 | 23 |
| TrOCR-base fine-tuned | 59 | 46 |
| Qwen2.5-VL-3B LoRA | 77 | 57 |

On unseen images, all 25 outputs of TrOCR-large-ft that are exactly a train
name are wrong. On seen images the same kind of output is usually right, so
"distrust train names" is not a usable rule without knowing which images are
unseen. The effect grows with training: TrOCR-large's best unseen checkpoint
was after one epoch, and every later epoch lowered train loss and raised seen
accuracy while unseen accuracy fell.

**Averaging seen and unseen CER can pick the wrong checkpoint.** For Qwen the
monitor kept improving because seen CER fell, while unseen accuracy peaked
mid-run (0.30) and ended at 0.26. Selecting on unseen utility directly would
have been better; this was noticed after the fact and not re-run.

Fine-tuning did fix Qwen's foreign-script outputs (24 of 719 val outputs
before, 0 after) but not its tendency to output a confident known name.

## From readings to predictions: when to abstain and when to snap

Because the fine-tuned model is confidently wrong on unseen names, the
system needs a rule for saying `UNSURE`. Candidate signals, checked on val:

* **Beam score.** Weak alone: dangerous outputs are about as confident as
  correct ones (median log-prob −0.18 vs −0.15 on val_unseen).
* **CLIP 1-NN agreement.** Not useful: CLIP also picks the visually similar
  training name, so it agrees with 16 of the 23 internally-snapped errors.
* **Disagreement with the zero-shot reader.** The zero-shot model reads the
  same image without having learned the training names. When the fine-tuned
  output is far (normalised edit distance) from the zero-shot one, the
  fine-tuned model has likely substituted a known name.

The policy (`src/postprocess.py`) abstains if the disagreement is above `tau`
or the beam score is below `min_score`. Otherwise it optionally snaps to the
lexicon: either `resolve` (unique nearest name) or `nbest` (first n-best
candidate that is exactly a lexicon name, within a score margin). 112 settings
were compared on val by mean U over {seen, unseen} × {L_train, L_full}.

Chosen: `tau = 0.7, min_score = −0.2, snap = nbest (margin 0.5)`
(`artifacts/snap_policy.json`).

| | seen acc | seen DER | unseen acc | unseen DER | unseen abstain | mean U |
|---|---|---|---|---|---|---|
| raw output | 0.783 | 0.072 | 0.472 | 0.105 | 0% | 0.18 |
| naive snap (L_train / L_full) | 0.843 / 0.850 | 0.080 / 0.072 | 0.384 / 0.734 | 0.275 / 0.105 | 0% | — |
| **chosen policy** (L_train / L_full) | 0.703 / 0.701 | **0.036** | 0.295 / 0.341 | **0.043** | 57% | **0.31** |
| same, without the zero-shot reader | | | | | | 0.28 |

The policy halves DER on both splits and turns unseen utility from negative to
positive. The cost is coverage: about a fifth of seen images and over half of
unseen images get `UNSURE`. With λ = 5 that trade is worth it, and a different
λ would give a different policy. Full results with intervals:
`results/policy_results.csv`. All 112 settings: `results/policy_grid.csv`.

**How much to trust these numbers.** The checkpoint and the policy were both
chosen on the same validation images, so the numbers above are optimistic. For
the policy, choosing on a random half of val and scoring on the other half (20
repeats) gives held-out mean U 0.285 vs 0.192 for no policy. So about 0.03 of
the 0.31 is selection optimism, and the gain over the raw output holds up.
Checkpoint selection adds further optimism that this does not measure. The
seen/unseen mix of the hidden test set is unknown, which is why both are
reported and neither is blended.

Inference runs both TrOCR-large models on each image (one after the other):
`predict.py` → `src/inference.py`.
