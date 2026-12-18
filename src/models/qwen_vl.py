from __future__ import annotations

import torch

from src.models.common import Candidates, clean_generation, dtype_kwargs, pick_device
from src.prompts import PROMPT


class QwenVL:
    """Qwen2.5-VL (or any chat VLM supported by AutoModelForImageTextToText).

    Greedy decoding; score = mean token log-prob of the answer. On T4 there is no
    bf16, so fp16 is used: check the first batch for garbage (e.g. '!!!!').
    """

    def __init__(self, model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct", device: str | None = None,
                 max_new_tokens: int = 24, max_pixels: int = 448 * 448, min_pixels: int = 64 * 28 * 28,
                 prompt: str = PROMPT, name: str | None = None, adapter: str | None = None):
        """``adapter``: optional LoRA adapter dir/repo (from ``src.train_qwen``), merged into the base."""
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.name = name or (adapter or model_id).rstrip("/").split("/")[-1]
        self.device = pick_device(device)
        self.processor = AutoProcessor.from_pretrained(model_id, min_pixels=min_pixels, max_pixels=max_pixels)
        self.processor.tokenizer.padding_side = "left"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, **dtype_kwargs(dtype)).to(self.device)
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter).merge_and_unload()
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        self.chat = self.processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        tok = self.processor.tokenizer
        self.stop_ids = {i for i in (tok.eos_token_id, tok.pad_token_id, tok.convert_tokens_to_ids("<|im_end|>"))
                         if i is not None}

    @torch.inference_mode()
    def _generate(self, images, k: int, clean: bool, **gen_kwargs) -> list[Candidates]:
        """k outputs per image, each with its mean token log-prob (up to the stop token)."""
        inputs = self.processor(text=[self.chat] * len(images), images=list(images),
                                return_tensors="pt", padding=True).to(self.device)
        out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, num_return_sequences=k,
                                  output_scores=True, return_dict_in_generate=True, **gen_kwargs)
        gen = out.sequences[:, inputs["input_ids"].shape[1]:]
        logp = self.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
        texts = self.processor.batch_decode(gen, skip_special_tokens=True)
        flat = []
        for i, t in enumerate(texts):
            n = 0
            for tid in gen[i].tolist():
                n += 1
                if tid in self.stop_ids:
                    break
            lp = logp[i, :n].float()
            lp = lp[torch.isfinite(lp)]
            flat.append((clean_generation(t) if clean else t.strip(), float(lp.mean()) if len(lp) else float("-inf")))
        return [flat[i * k:(i + 1) * k] for i in range(len(images))]

    def predict(self, images) -> list[Candidates]:
        return self._generate(images, 1, clean=True, do_sample=False)

    def sample(self, images, k: int = 8, temperature: float = 1.0) -> list[Candidates]:
        """k independent samples per image, raw text (no cleanup: the reward judges what the policy writes).

        top_k/top_p are set explicitly because Qwen's generation_config ships near-greedy defaults.
        """
        return self._generate(images, k, clean=False, do_sample=True, temperature=temperature, top_k=0, top_p=1.0)
