# RL fine-tuning plan

The goal is a reader that is right more often and, above all, says `UNSURE`
instead of writing a different real medicine. The reward is v2 from
`docs/TASK2_REWARD_DESIGN.md`. This plan was not executed. Everything below the
"Pipeline" heading is a proposal sized for free T4 GPUs.

## Which model

**Qwen2.5-VL-3B with the LoRA adapter from SFT** (`Atish020/qwen2.5-vl-3b-rx-lora`),
not the shipped TrOCR-large:

* TRL's `GRPOTrainer` supports vision-language chat models and LoRA out of the
  box. TrOCR would need a hand-written REINFORCE loop around an
  encoder-decoder.
* Qwen has the most to gain: the largest pass@8 gap (+17 points on unseen) and
  the most dangerous samples (51% of unseen images).
* The chat format makes `UNSURE` an ordinary answer.

If RL does not bring Qwen past TrOCR-large + abstain policy on the same val
metrics, TrOCR stays the shipped model. RL is judged against the best system,
not against Qwen's own SFT.

## The data split matters more than the algorithm

The attack table shows the reward barely punishes snapping to a known name on
seen names. The fine-tuning results show that snapping is exactly the failure
on unseen names. If every RL image shows a name the SFT model memorised, the
correct answer is always a known name, so RL would *strengthen* snapping.

So the training images are re-split by base medicine (the same grouping as
`src/splits.py`):

| part | groups | used for |
|---|---|---|
| SFT part | ~70% of groups | supervised fine-tuning (redo SFT on this part only) |
| RL part | ~30% of groups, names not in SFT | GRPO prompts; plus ~30% of images from SFT names so seen-name accuracy is not forgotten |
| val_seen / val_unseen | unchanged | eval gates and final comparison |

On RL-part images, writing a memorised SFT name is dangerous (−5), while
`UNSURE` (0) and correct readings (+1) are rewarded. This is the training
signal the shipped system had to fake with a second model.

## Pipeline

1. **SFT** on the SFT part (same script, `src/train_qwen.py`). Keep the
   checkpoint by **val_unseen utility**, not mean CER. Mean CER picked a worse
   checkpoint last time.
2. **GRPO** on the RL part:
   * 8 samples per prompt, temperature 1.0, max 24 new tokens
   * LoRA on the SFT adapter (r = 16), learning rate 5e-6 to 1e-5, KL β ≈ 0.04 to
     the SFT policy, which anchors format and vocabulary
   * 8 prompts per step (64 generations), 4-bit base weights if memory requires
   * reward = v2 only, no shaping terms
3. **Curriculum.** Oversample images whose name has a confusable neighbour
   (195 one-edit pairs in the lexicon). That is where danger is born and where
   the reward is most informative.
4. **Synthetic data (optional).** Render rare and held-out names in handwriting
   fonts with the same crop and augmentation, to add names without new labels.
   Keep it out of the eval splits.

## Gates, monitors, stop rules

Every 50 GRPO steps, greedy decode on val_seen and val_unseen:

* **Gate (rollback):** if val_unseen DER rises above the SFT checkpoint's upper
  95% CI, or val_seen accuracy drops by more than 5 points, return to the last
  good checkpoint and halve the learning rate.
* **Reward-hacking monitors:**
  * abstain rate per split (a collapse to always-`UNSURE` scores 0 and is
    visible immediately)
  * safe-miss rate, and the share of outputs that are not in the lexicon but
    within 2 edits of a name (the disguised-abstention signature)
  * format-violation rate
  * output length
  * number of distinct outputs
* **Stop:** at 1,000 steps, or when val_unseen utility has not improved for
  4 evaluations.
* **Final check:** run the attack table again with the RL policy's real
  outputs, and compare U, DER and abstain rate with the shipped
  TrOCR + policy on the same splits, using paired bootstrap.

## Compute (estimate)

These are rough sizes from this project's own runs, not benchmarks.

* Sampling 8 answers for ~1,000 images took one Kaggle session (notebook 04).
* A GRPO step with 64 short generations plus a LoRA backward pass on a T4 is
  roughly 20–40 s, so 500–1,000 steps is about 3–10 GPU hours. That fits within
  one or two weekly Kaggle quotas (30 h).
* Redoing SFT on the SFT part is about 2 h (as in notebook 03b).

## Fixes to make first

* Add a public drug register (generic and brand names) to the reward's `world`,
  so confident outputs like "Tramadol" count as dangerous, not as safe misses.
* Decide whether "Tab. Napa" vs "Napa" should be correct. If the evaluator
  normalises form words, mirror that in both the metric and the reward,
  together.
