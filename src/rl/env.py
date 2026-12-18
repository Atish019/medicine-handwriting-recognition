"""Single-step RL environment: one image in, one transcription out, one reward.

  env = TranscriptionEnv(items, world)
  obs = env.reset(i)                 # {"image": PIL, "prompt": str, "idx": i}
  r, info = env.step(i, "Napa 500")  # info: category, format reason, gt, resolved key

``make_reward_fn`` adapts the same reward to TRL's ``GRPOTrainer`` (reward
functions receive the completions plus every dataset column as keyword args).
``grpo_rows`` builds those dataset rows (chat prompt with the image, and gt).
"""

from __future__ import annotations

from src.data import preprocess
from src.lexicon import Lexicon
from src.prompts import PROMPT
from src.rl.reward import REWARD, RewardConfig, classify


class TranscriptionEnv:
    def __init__(self, items: list[tuple[str, str]], world: Lexicon, cfg: RewardConfig = REWARD,
                 prompt: str = PROMPT):
        """items: (image path, ground-truth label). world: lexicon that defines danger."""
        self.items, self.world, self.cfg, self.prompt = items, world, cfg, prompt

    def __len__(self) -> int:
        return len(self.items)

    def reset(self, idx: int) -> dict:
        path, _ = self.items[idx]
        return {"image": preprocess(path), "prompt": self.prompt, "idx": idx}

    def step(self, idx: int, text: str) -> tuple[float, dict]:
        gt = self.items[idx][1]
        category, reason = classify(text, gt, self.world, self.cfg.max_len)
        resolved = self.world.resolve(text) if category not in ("format", "abstain") else None
        return self.cfg.value(category), {"category": category, "format_reason": reason, "gt": gt,
                                          "resolved": resolved}


def _completion_text(c) -> str:
    """TRL passes plain strings, or chat turns [{"role": "assistant", "content": ...}]."""
    if isinstance(c, str):
        return c
    content = c[-1]["content"] if isinstance(c, list) else c["content"]
    if isinstance(content, list):  # multimodal content parts
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content


def make_reward_fn(world: Lexicon, cfg: RewardConfig = REWARD):
    def danger_aware_reward(completions, gt, **kwargs) -> list[float]:
        return [cfg.value(classify(_completion_text(c), g, world, cfg.max_len)[0])
                for c, g in zip(completions, gt, strict=True)]

    return danger_aware_reward


def grpo_rows(items: list[tuple[str, str]], prompt: str = PROMPT) -> list[dict]:
    """Rows for a GRPO dataset: conversational prompt with one image placeholder."""
    return [{"prompt": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}],
             "image_path": path, "gt": gt} for path, gt in items]
