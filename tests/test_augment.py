import random

import numpy as np
import pytest
from PIL import Image, ImageDraw

pytest.importorskip("cv2")
from src.data import augment  # noqa: E402


def _word():
    img = Image.new("RGB", (300, 100), "white")
    ImageDraw.Draw(img).rectangle((20, 30, 280, 70), fill="black")
    return img


def test_augment_keeps_ink_inside_frame():
    for seed in range(50):
        out = np.asarray(augment(_word(), random.Random(seed)).convert("L"))
        assert out.min() < 100  # ink still there
        border = np.concatenate([out[0], out[-1], out[:, 0], out[:, -1]])
        assert border.min() > 200, f"seed {seed}: ink touches the border (letters would be cut)"


def test_augment_is_seeded():
    a = np.asarray(augment(_word(), random.Random(7)))
    b = np.asarray(augment(_word(), random.Random(7)))
    assert (a == b).all()
