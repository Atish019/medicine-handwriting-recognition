"""End-to-end inference used by ``predict.py``.

images dir -> crop_word -> fine-tuned TrOCR-large (beam n-best)
                        -> zero-shot TrOCR-large (only if the policy needs it)
           -> postprocess policy (abstain / lexicon snap) -> one prediction per image

Models are loaded one after the other, so peak GPU memory is one TrOCR-large.
Every file in the directory gets a row: an image that cannot be read gets
``UNSURE`` instead of crashing the run.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from src.data import list_images, preprocess
from src.lexicon import ABSTAIN_TOKEN, Lexicon, load_lexicon
from src.postprocess import Policy, apply_policy

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
DEFAULT_CONFIG = ARTIFACTS / "model_config.json"


def load_config(path: str | Path = DEFAULT_CONFIG) -> tuple[dict, Policy]:
    path = Path(path)
    cfg = json.loads(path.read_text())
    policy = Policy.from_json(path.parent / cfg["policy"])
    return cfg, policy


def _read_all(paths: list[Path], log) -> tuple[list[Path], dict]:
    """Preprocess every image once; returns (readable paths, {name: image})."""
    images, ok = {}, []
    for p in paths:
        try:
            images[p.name] = preprocess(p)
            ok.append(p)
        except Exception as e:  # unreadable/corrupt file: abstain on it, keep going
            log(f"  could not read {p.name}: {e!r} -> {ABSTAIN_TOKEN}")
    return ok, images


def _run(model_cfg: dict, cfg: dict, names: list[str], images: dict, batch_size: int, device, log) -> dict:
    from src.models import free
    from src.models.trocr import TrOCR

    t0 = time.time()
    m = TrOCR(model_id=model_cfg["model_id"], revision=model_cfg.get("revision"), device=device,
              num_beams=cfg["num_beams"], n_best=cfg["n_best"], max_new_tokens=cfg["max_new_tokens"])
    out = {}
    for i in range(0, len(names), batch_size):
        chunk = names[i:i + batch_size]
        for n, c in zip(chunk, m.predict([images[n] for n in chunk]), strict=True):
            out[n] = c
        if (i // batch_size) % 10 == 0:
            log(f"  {model_cfg['model_id']}: {i + len(chunk)}/{len(names)}")
    del m
    free()
    log(f"  {model_cfg['model_id']}: done in {time.time() - t0:.0f}s")
    return out


def predict_dir(images_dir: str | Path, lexicon: str | Path | Lexicon, config: str | Path = DEFAULT_CONFIG,
                batch_size: int = 8, device: str | None = None, log=print) -> list[tuple[str, str]]:
    cfg, policy = load_config(config)
    lex = lexicon if isinstance(lexicon, Lexicon) else load_lexicon(lexicon)
    paths = list_images(images_dir)
    if not paths:
        raise SystemExit(f"no images found in {images_dir}")
    log(f"{len(paths)} images, lexicon {len(lex)} names, policy {policy}")

    ok, images = _read_all(paths, log)
    names = [p.name for p in ok]
    ft = _run(cfg["ft"], cfg, names, images, batch_size, device, log)
    zs = _run(cfg["zs"], cfg, names, images, batch_size, device, log) if policy.needs_zs else {}

    rows = []
    for p in paths:
        if p.name not in ft:
            rows.append((p.name, ABSTAIN_TOKEN))
        else:
            rows.append((p.name, apply_policy(ft[p.name], zs.get(p.name), lex, policy)))
    return rows
