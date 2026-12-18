"""Image loading and preprocessing shared by every model and by predict.py.

The raw images are 512x512 binarised word crops with white margins and, at
times, stray pen marks. ``crop_word``:

1. binarises, then dilates so the strokes of a letter merge into blobs;
2. drops only tiny specks (blobs holding < ``speck_frac`` of all ink);
3. crops the union of everything else with white padding.

Cutting a real letter is far worse than keeping a stray mark, so the rule is
deliberately conservative. An earlier version also dropped mid-sized blobs that
touched the image border; that cut real letters ("Diet" -> "Di"), because big
handwriting often runs to the edge of these crops.

If anything goes wrong it falls back to the full image, never raises.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(directory: str | Path) -> list[Path]:
    return sorted(p for p in Path(directory).iterdir() if p.suffix.lower() in IMAGE_EXTS and p.is_file())


def load_rgb(path: str | Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def crop_word(img: Image.Image, pad_frac: float = 0.10, ink_thresh: int = 128,
              speck_frac: float = 0.01) -> Image.Image:
    try:
        import cv2
    except ImportError:  # pragma: no cover
        return img

    try:
        gray = np.asarray(img.convert("L"))
        ink = (gray < ink_thresh).astype(np.uint8)
        if ink.sum() == 0:
            return img
        h, w = ink.shape
        k = max(3, w // 100)  # small: only joins pieces of one stroke
        merged = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
        if n <= 1:
            return img

        total = int(ink.sum())
        kept = np.zeros_like(ink, dtype=bool)
        for i in range(1, n):
            blob = labels == i
            if ink[blob].sum() >= speck_frac * total:  # real ink mass, not dilated area
                kept |= blob
        ys, xs = np.nonzero(kept & (ink > 0))
        if len(xs) == 0:
            return img
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        if x1 - x0 < 4 or y1 - y0 < 4:
            return img

        crop = img.crop((x0, y0, x1, y1))
        pad = int(pad_frac * max(crop.size))
        out = Image.new("RGB", (crop.width + 2 * pad, crop.height + 2 * pad), "white")
        out.paste(crop, (pad, pad))
        return out
    except Exception:  # noqa: BLE001 - preprocessing must never kill a prediction run
        return img


def pad_to_aspect(img: Image.Image, aspect: float = 1.0) -> Image.Image:
    """White-pad to a width/height ratio without distorting the strokes."""
    w, h = img.size
    if w / h > aspect:
        new_w, new_h = w, round(w / aspect)
    else:
        new_w, new_h = round(h * aspect), h
    out = Image.new("RGB", (new_w, new_h), "white")
    out.paste(img, ((new_w - w) // 2, (new_h - h) // 2))
    return out


def augment(img: Image.Image, rng) -> Image.Image:
    """Training-time augmentation that keeps the word readable and inside the frame.

    Stroke thickness (erode/dilate), small rotation, scale and horizontal shear.
    No flips: mirrored handwriting is not handwriting. ``rng`` is a random.Random.
    """
    import cv2

    a = np.asarray(img.convert("L"))
    pad = int(0.08 * max(a.shape))  # room so rotation/shear never cut letters
    a = cv2.copyMakeBorder(a, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    r = rng.random()
    if r < 0.25:
        a = cv2.erode(a, np.ones((2, 2), np.uint8))  # min-filter on white bg = thicker ink
    elif r < 0.45:
        a = cv2.dilate(a, np.ones((2, 2), np.uint8))  # thinner ink
    h, w = a.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-4, 4), rng.uniform(0.9, 1.05))
    m[0, 1] += rng.uniform(-0.12, 0.12)
    m[0, 2] -= m[0, 1] * h / 2  # keep the sheared word centred
    a = cv2.warpAffine(a, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
    return Image.fromarray(a).convert("RGB")


def preprocess(path: str | Path, aspect: float | None = None) -> Image.Image:
    img = crop_word(load_rgb(path))
    return pad_to_aspect(img, aspect) if aspect else img
