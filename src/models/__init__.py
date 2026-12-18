"""Model wrappers with one interface: ``predict(images) -> list[list[(text, score)]]``.

Each inner list holds candidates for one image, best first. ``score`` is a
log-probability-like confidence (higher = more confident); only its ordering
within one model is meaningful. Heavy imports happen inside each wrapper so
that importing this package never needs a GPU stack.
"""

from __future__ import annotations

import gc


def build(kind: str, device: str | None = None, **kw):
    """Factory used by notebooks and predict.py. ``kind`` picks the wrapper;
    ``name=`` (optional, in ``kw``) is the display name stored on the wrapper."""
    name = kind
    if name.startswith("trocr"):
        from src.models.trocr import TrOCR

        return TrOCR(device=device, **kw)
    if name.startswith("qwen"):
        from src.models.qwen_vl import QwenVL

        return QwenVL(device=device, **kw)
    if name.startswith("florence"):
        from src.models.florence import Florence2

        return Florence2(device=device, **kw)
    if name.startswith("clip"):
        from src.models.clip_knn import ClipKNN

        return ClipKNN(device=device, **kw)
    raise ValueError(f"unknown model {name!r}")


def free(model=None) -> None:
    """Collect garbage and empty the CUDA cache.

    This can NOT delete the caller's variables: a model stays on the GPU while any
    name (e.g. a notebook global ``q``) still points at it. Do ``del q`` first.
    """
    import torch

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
