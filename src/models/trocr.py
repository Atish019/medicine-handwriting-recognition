from __future__ import annotations

import torch

from src.models.common import Candidates, clean_generation, pick_device


class TrOCR:
    """TrOCR encoder-decoder. Beam search returns an n-best list with scores
    (length-normalised sequence log-probs), which the snap policy uses later."""

    def __init__(self, model_id: str = "microsoft/trocr-base-handwritten", device: str | None = None,
                 num_beams: int = 5, n_best: int = 5, max_new_tokens: int = 24, fp16: bool = True,
                 name: str | None = None, revision: str | None = None):
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        self.name = name or model_id.split("/")[-1]
        self.device = pick_device(device)
        self.processor = TrOCRProcessor.from_pretrained(model_id, revision=revision)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_id, revision=revision).to(self.device).eval()
        if fp16 and self.device == "cuda":
            self.model.half()
        self.num_beams, self.n_best, self.max_new_tokens = num_beams, min(n_best, num_beams), max_new_tokens

    @torch.inference_mode()
    def predict(self, images) -> list[Candidates]:
        pv = self.processor(images=images, return_tensors="pt").pixel_values
        pv = pv.to(self.device, dtype=self.model.dtype)
        out = self.model.generate(
            pv,
            num_beams=self.num_beams,
            num_return_sequences=self.n_best,
            max_new_tokens=self.max_new_tokens,
            early_stopping=True,
            output_scores=True,
            return_dict_in_generate=True,
        )
        texts = self.processor.batch_decode(out.sequences, skip_special_tokens=True)
        scores = out.sequences_scores.float().cpu().tolist()
        res = []
        for i in range(len(images)):
            seen, cands = set(), []
            for t, s in zip(texts[i * self.n_best:(i + 1) * self.n_best],
                            scores[i * self.n_best:(i + 1) * self.n_best]):
                t = clean_generation(t)
                if t not in seen:
                    seen.add(t)
                    cands.append((t, s))
            res.append(cands)
        return res

    @torch.inference_mode()
    def sample(self, images, k: int = 8, temperature: float = 1.0) -> list[Candidates]:
        """k ancestral samples per image (raw text) with mean token log-prob up to EOS."""
        pv = self.processor(images=images, return_tensors="pt").pixel_values
        pv = pv.to(self.device, dtype=self.model.dtype)
        out = self.model.generate(pv, do_sample=True, num_beams=1, num_return_sequences=k, temperature=temperature,
                                  top_k=0, top_p=1.0, max_new_tokens=self.max_new_tokens,
                                  output_scores=True, return_dict_in_generate=True)
        logp = self.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
        gen = out.sequences[:, 1:]  # drop the decoder start token; aligned with scores
        eos = self.model.generation_config.eos_token_id
        texts = self.processor.batch_decode(out.sequences, skip_special_tokens=True)
        flat = []
        for i, t in enumerate(texts):
            n = 0
            for tid in gen[i].tolist():
                n += 1
                if tid == eos:
                    break
            lp = logp[i, :n].float()
            lp = lp[torch.isfinite(lp)]
            flat.append((t.strip(), float(lp.mean()) if len(lp) else float("-inf")))
        return [flat[i * k:(i + 1) * k] for i in range(len(images))]
