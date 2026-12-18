from __future__ import annotations

import torch

from src.models.common import Candidates, clean_generation, dtype_kwargs, pick_device

# Native transformers port first; Microsoft's remote-code checkpoint as fallback
# (its custom code breaks on several recent transformers releases).
SOURCES = (
    ("florence-community/Florence-2-large", False),
    ("microsoft/Florence-2-large", True),
)


class Florence2:
    """Florence-2 with the '<OCR>' task prompt. Beam search, top-1 only."""

    def __init__(self, device: str | None = None, num_beams: int = 3, max_new_tokens: int = 24,
                 sources=SOURCES, name: str = "florence-2-large"):
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor

        self.name = name
        self.device = pick_device(device)
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        errors = []
        for model_id, remote in sources:
            try:
                self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=remote)
                cls = AutoModelForCausalLM if remote else AutoModelForImageTextToText
                self.model = cls.from_pretrained(model_id, trust_remote_code=remote,
                                                 **dtype_kwargs(self.dtype)).to(self.device).eval()
                self.model_id = model_id
                break
            except Exception as e:  # noqa: BLE001 - try the next source, report all at the end
                errors.append(f"{model_id}: {type(e).__name__}: {e}")
        else:
            raise RuntimeError("Florence-2 failed to load:\n" + "\n".join(errors))
        print("Florence-2 loaded from", self.model_id)
        self.num_beams, self.max_new_tokens = num_beams, max_new_tokens

    @torch.inference_mode()
    def predict(self, images) -> list[Candidates]:
        inputs = self.processor(text=["<OCR>"] * len(images), images=list(images), return_tensors="pt")
        inputs = inputs.to(self.device, self.dtype)
        out = self.model.generate(input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"],
                                  max_new_tokens=self.max_new_tokens, num_beams=self.num_beams,
                                  do_sample=False)
        texts = self.processor.batch_decode(out, skip_special_tokens=True)
        return [[(clean_generation(t), 0.0)] for t in texts]
