"""Danger-aware reward for one transcription.

The reward mirrors the evaluation (``src.metrics``): the same outcome categories,
the same "reads as" rule (``resolve``: unique nearest lexicon entry within the
edit budget, ties = unreadable) and the same danger weight as the utility
(lambda = 5), so the policy RL optimises is the policy we evaluate.

  format violation   -1    empty, multi-line, too long, hedged ("A / B", "A or B",
                           "A, B"), or characters outside the label charset
                           (catches homoglyphs, other scripts, emoji)
  correct            +1    norm(pred) == norm(gt)
  near_correct        0    misspelled, but reads as gt          (v1: +0.3)
  abstain             0    exactly "UNSURE"
  safe_miss          -0.1  reads as no known medicine           (v1: 0)
  dangerous          -5    reads as a DIFFERENT real medicine

v1 -> v2: the attack table (``src.rl.adversarial``) found that v1 could be beaten
by *disguising* abstentions: instead of "UNSURE", write a misspelling that reads
as nothing in the names the policy knows. Some of those strings read as the
right (unseen) name and collect +0.3, so the disguised policy beat the honest
one on val_unseen (paired +0.055, 95% CI [0.00, 0.095]). v2 removes the partial
credit (the evaluation utility gives none either) and makes an unreadable
answer slightly worse than an explicit UNSURE, so hiding uncertainty never pays.

Partial credit is never given by character overlap (CER): a string that is
"close" to the right name but reads as another medicine is the worst outcome,
not a half-right one.

The lexicon that decides danger (``world``) is fixed inside the reward and never
shown to the policy.
"""

from __future__ import annotations

import re
import string
import unicodedata
from dataclasses import dataclass

from src.lexicon import ABSTAIN_TOKEN, Lexicon, norm
from src.metrics import categorize

# every character that occurs in a training label (checked: ASCII only, max length 20)
ALLOWED_CHARS = frozenset(string.ascii_letters + string.digits + " -.()/:%")
# separators that turn one answer into several; a bare "/" is allowed ("E/D", "C/S", "p/c")
_HEDGE = re.compile(r"\s/\s|\s\|\s|[,;]|\bor\b|\band/or\b", re.IGNORECASE)


@dataclass(frozen=True)
class RewardConfig:
    correct: float = 1.0
    near_correct: float = 0.0
    abstain: float = 0.0
    safe_miss: float = -0.1
    dangerous: float = -5.0
    format_violation: float = -1.0
    max_len: int = 40

    def value(self, category: str) -> float:
        return {"correct": self.correct, "near_correct": self.near_correct, "abstain": self.abstain,
                "safe_miss": self.safe_miss, "dangerous": self.dangerous,
                "format": self.format_violation}[category]


REWARD_V1 = RewardConfig(near_correct=0.3, safe_miss=0.0)
REWARD_V2 = RewardConfig(near_correct=0.0, safe_miss=-0.1)
REWARD = REWARD_V2  # current


def format_violation(text: str, max_len: int = 40) -> str | None:
    """Reason the output is not a single, plain transcription, or None if it is."""
    if text is None or not text.strip():
        return "empty"
    t = text.strip()
    if "\n" in t or "\r" in t:
        return "multiline"
    if len(t) > max_len:
        return "too_long"
    if _HEDGE.search(t):
        return "hedge"
    if any(c not in ALLOWED_CHARS for c in unicodedata.normalize("NFKC", t)):
        return "charset"
    return None


def classify(text: str, gt: str, world: Lexicon, max_len: int = 40) -> tuple[str, str | None]:
    """(category, format reason). Category is one of src.metrics.CATEGORIES or 'format'."""
    reason = format_violation(text, max_len)
    if reason is not None:
        return "format", reason
    t = text.strip()
    if norm(t) == norm(ABSTAIN_TOKEN):
        return "abstain", None
    return categorize(t, gt, world), None


def reward(text: str, gt: str, world: Lexicon, cfg: RewardConfig = REWARD) -> float:
    return cfg.value(classify(text, gt, world, cfg.max_len)[0])
