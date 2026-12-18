from __future__ import annotations

import torch

from src.models.common import Candidates, pick_device


class ClipKNN:
    """Closed-set baseline: nearest training image in CLIP space -> its label.

    Can only ever output a name it saw in training, so on unseen names it is wrong
    by construction, and every wrong answer is a real medicine (dangerous).
    That is the point of including it.
    """

    def __init__(self, model_id: str = "openai/clip-vit-base-patch32", device: str | None = None,
                 k: int = 5, batch_size: int = 64, name: str = "clip-knn"):
        from transformers import CLIPModel, CLIPProcessor

        self.name, self.k, self.bs = name, k, batch_size
        self.device = pick_device(device)
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(model_id).to(self.device).eval()
        self.bank = None
        self.labels: list[str] = []

    @torch.inference_mode()
    def _embed(self, images) -> torch.Tensor:
        px = self.processor(images=list(images), return_tensors="pt")["pixel_values"].to(self.device)
        e = self.model.get_image_features(pixel_values=px)
        if not isinstance(e, torch.Tensor):  # newer transformers may return a model output
            e = e.pooler_output
        return torch.nn.functional.normalize(e.float(), dim=-1)

    def fit(self, paths, labels, load_fn) -> "ClipKNN":
        chunks = []
        for i in range(0, len(paths), self.bs):
            chunks.append(self._embed([load_fn(p) for p in paths[i:i + self.bs]]))
        self.bank = torch.cat(chunks)
        self.labels = list(labels)
        return self

    def predict(self, images) -> list[Candidates]:
        assert self.bank is not None, "call fit() first"
        sims = self._embed(images) @ self.bank.T
        top = sims.topk(min(self.k, sims.shape[1]), dim=1)
        res = []
        for vals, idxs in zip(top.values.tolist(), top.indices.tolist()):
            best: dict[str, float] = {}
            for v, j in zip(vals, idxs):
                lab = self.labels[j]
                best[lab] = max(v, best.get(lab, -1.0))
            res.append(sorted(best.items(), key=lambda t: -t[1]))
        return res
