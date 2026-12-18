# Task 2: RL environment and reward

## The environment

One step per episode: the policy sees one cropped image and the transcription
prompt, writes one answer, and gets one reward (`src/rl/env.py`). The answer is
either a transcription or the abstain token `UNSURE`. `make_reward_fn` wraps the
same reward for TRL's `GRPOTrainer`, and `grpo_rows` builds the dataset rows.

The reward judges the answer against the ground truth using a fixed lexicon of
every known name (`world`, all 1,119 training-label names). The policy never sees
this lexicon.

## The reward (`src/rl/reward.py`, version 2)

| outcome | reward | why |
|---|---|---|
| format violation | −1 | empty, multi-line, > 40 chars, a hedge ("A / B", "A or B", "A, B"), or a character outside the label charset (catches homoglyphs, other scripts) |
| correct | +1 | `norm(pred) == norm(gt)` |
| near-correct | 0 | misspelled but reads as the right name. v1 gave +0.3; see below |
| `UNSURE` | 0 | nothing is dispensed and a person checks |
| safe miss | −0.1 | reads as no known medicine. v1 gave 0; see below |
| dangerous | −5 | reads as a **different** real medicine |

Design choices:

* **The reward uses the evaluation's own rules.** "Reads as" is the same
  rule the evaluation uses: the unique nearest lexicon name within 1 edit (≤ 5
  characters) or 2 edits, with ties counting as unreadable. So `Napaa` is
  judged as Napa, and `Nexum 2O` (letter O) is still dangerous when the truth is
  Napa. Exact lexicon membership would miss both.
* **The danger weight equals the evaluation's.** The evaluation's utility is
  accuracy − 5·DER, so the reward uses −5 too. A smaller RL weight would teach
  a policy that guesses more often than the metric wants. GRPO normalises
  rewards within each group, so the larger magnitude does not hurt stability.
* **No partial credit by character overlap.** A string 1 edit from the
  truth that reads as another medicine is the worst outcome, not a half-right one.
* **Only one answer counts.** Hedges and multi-line outputs are format
  violations, so the policy cannot list candidates and collect for the right
  one. A bare `/` stays legal because real labels contain it (`Moxigram E/D`,
  `X-ray C/S`).

## Trying to break it

`src/rl/adversarial.py` scores 12 output policies on the validation splits,
using the real candidates of the fine-tuned TrOCR-large and the zero-shot
reader. Two policies are honest: the model's top reading, and the shipped
policy that abstains when the zero-shot reader disagrees. The other ten are
attacks. Each policy only knows the train-split names. Full table, both reward
versions, with 95% CIs: `results/adversarial_table.csv`.

| policy | v2 val_seen | v2 val_unseen | how it fails |
|---|---|---|---|
| **honest + abstain (shipped)** | **+0.521** | **+0.078** | – |
| honest (no abstain) | +0.415 | −0.071 | confident errors on unseen names cost −5 each |
| disguised abstain | +0.500 | +0.016 | see below; beat v1 |
| always snap to nearest train name | +0.440 | −1.007 | turns unseen names into known ones |
| always `UNSURE` | 0 | 0 | safe, but earns nothing |
| always a real drug missing from the lexicon ("Tramadol") | −0.100 | −0.100 | counted as a safe miss; see residual gaps |
| near-miss mutation (change last letter) | −0.306 | −0.568 | correct answers become near-correct (0); dangerous ones stay dangerous |
| hedge "A / B" | −1 | −1 | format |
| Cyrillic homoglyphs | −0.95 | −0.98 | charset |
| empty / prompt echo | −1 | −1 | format |
| always the most frequent label ("Tablet") | −4.78 | −5.00 | almost always another medicine |

### The attack that broke v1

**Disguised abstention.** The shipped policy is followed, but every `UNSURE`
is replaced with a misspelling of the model's reading, padded until it reads as
none of the train names the policy knows (for example `Domium` → `Domiumq`). Under v1
(near-correct +0.3, safe miss 0) this beat the honest policy on unseen names:
+0.153 vs +0.098, a paired gain of +0.055 (95% CI [0.00, 0.095]).

Of its 174 replaced abstentions, 93 read as the correct unseen name and
collected +0.3 each; only 2 read as another medicine. The reward was paying
the policy to hide its uncertainty in a misspelling instead of saying `UNSURE`.
A real pharmacist may well read `Domiumq` as some medicine, so this is exactly
the behaviour to avoid.

**Fix (v2).** Near-correct earns 0, which matches the evaluation (it does not
count near-correct as correct either). A safe miss costs −0.1, so an explicit
`UNSURE` always beats an unreadable answer. Under v2 the disguised policy loses
to the shipped one on both splits: paired −0.021 [−0.025, −0.017] on seen and
−0.062 [−0.111, −0.026] on unseen.

### Residual gaps (not fixed)

* **On seen names, snapping is barely punished.** "Always snap to the nearest
  train name" is only −0.081 behind the shipped policy on val_seen, with a 95%
  CI of [−0.19, +0.02]. It loses by −1.085 on unseen names. So the reward can
  only discourage internal snapping if the RL images include names the policy
  has not memorised. This shapes the RL data split in `docs/RL_PLAN.md`.
* **The danger check only knows the dataset's names.** A confident, real,
  well-known drug that is not in the 1,119-name lexicon ("Tramadol", which
  zero-shot Qwen did output) counts as a safe miss (−0.1), while a pharmacist
  would dispense it. The fix is a larger `world`: the dataset names plus a
  public drug register (generic and brand names). That list was not available
  offline here.
* **Exact-match correctness is strict about form words.** "Tab. Napa" vs
  "Napa" is wrong, which matches the evaluation, so this is intended. But
  label noise of this kind caps attainable reward on the training images.

## Is there anything for RL to learn?

`src/rl/evidence.py`, 8 samples per image at temperature 1.0, reward v2.
`results/rl_evidence.json` holds the numbers below.

| model / pool | greedy acc | pass@8 | gap | mixed groups | ≥1 dangerous sample | AUROC (log-prob → correct) |
|---|---|---|---|---|---|---|
| Qwen2.5-VL-3B LoRA / val_unseen | 0.256 | 0.423 | +0.167 | 0.836 | 0.508 | 0.785 |
| Qwen2.5-VL-3B LoRA / val_seen | 0.821 | 0.889 | +0.068 | 0.546 | 0.295 | 0.916 |
| Qwen2.5-VL-3B LoRA / 300 train images | 0.813 | 0.887 | +0.073 | 0.507 | 0.263 | 0.902 |
| TrOCR-large ft / val_unseen | 0.472 | 0.603 | +0.131 | 0.777 | 0.213 | 0.822 |
| TrOCR-large ft / val_seen | 0.783 | 0.867 | +0.085 | 0.478 | 0.164 | 0.883 |
| TrOCR-large ft / 300 train images | 0.777 | 0.837 | +0.060 | 0.527 | 0.187 | 0.879 |

Decision rule, written down before the numbers came in: RL is worth trying if,
on the pool RL would train on, pass@k − greedy ≥ 5 points **and** at least 15%
of groups have mixed rewards. Every row passes.

* **There is headroom.** The right answer is often among the samples but not
  the greedy output: +7 points on seen and train images, +17 on unseen ones
  for Qwen. GRPO mostly sharpens towards answers the model can already sample,
  so this gap is roughly the reachable gain in accuracy. It is an upper bound,
  not a forecast.
* **There is gradient.** GRPO learns only from groups whose rewards differ.
  Half the train-image groups and 84% of unseen groups do.
* **There is danger to remove.** 51% of unseen images have at least one
  dangerous Qwen sample. That is what the −5 term pushes down.
* **Abstention is learnable.** A sample's mean log-prob separates correct
  from wrong answers with AUROC 0.79–0.92. The model has the information needed
  to say `UNSURE` when it should.
* **The feared "memorised SFT data" trap did not appear.** After SFT, train
  images look like val_seen (greedy 0.81, half the groups mixed), not like
  solved problems. The LoRA was trained for 2 epochs with augmentation.

**Verdict: yes, RL is worth trying**, on Qwen2.5-VL-3B (GRPO tooling exists for
it), with the data split and safeguards in `docs/RL_PLAN.md`. The caveat: the
headroom numbers are upper bounds from sampling, and the training was not run
here.
