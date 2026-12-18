from __future__ import annotations

import re

Candidates = list[tuple[str, float]]

_WRAP = re.compile(r"^[\s\"'`*]+|[\s\"'`*]+$")


def pick_device(device: str | None = None) -> str:
    import torch

    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def dtype_kwargs(dtype) -> dict:
    """transformers renamed ``torch_dtype`` -> ``dtype`` in 4.56."""
    import transformers

    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


_DETACHED_DOT = re.compile(r"\s+\.$")


def clean_generation(text: str) -> str:
    """Minimal, model-agnostic cleanup: first line, no wrapping quotes/markdown,
    no *detached* trailing period ("Napa ." -> "Napa").

    TrOCR (IAM-trained) ends almost every output with " .". No training label ends
    with space+period, so this is safe; attached dots ("Tab.", "TAB. BEKLO") are
    kept, and case is never changed. Every model gets exactly the same cleanup.
    """
    text = (text or "").strip().splitlines()[0] if (text or "").strip() else ""
    text = _WRAP.sub("", text)
    return _DETACHED_DOT.sub("", text).strip()
