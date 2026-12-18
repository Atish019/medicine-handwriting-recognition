import numpy as np
import pytest
from PIL import Image, ImageDraw

pytest.importorskip("cv2")
from src.data import crop_word  # noqa: E402


def _canvas():
    return Image.new("RGB", (512, 512), "white")


def test_crop_keeps_letters_touching_border():
    # regression: "Diet" lost "et" because that blob touched the right edge
    img = _canvas()
    d = ImageDraw.Draw(img)
    d.rectangle((100, 200, 250, 300), fill="black")  # "Di"
    d.rectangle((300, 200, 511, 300), fill="black")  # "et" running to the edge
    out = crop_word(img, pad_frac=0)
    assert out.size[0] >= 411  # both parts kept


def test_crop_drops_tiny_speck():
    img = _canvas()
    d = ImageDraw.Draw(img)
    d.rectangle((150, 200, 350, 300), fill="black")
    d.rectangle((5, 5, 7, 7), fill="black")  # speck far away
    out = crop_word(img, pad_frac=0)
    assert out.size == (201, 101)


def test_crop_blank_image_falls_back():
    img = _canvas()
    assert crop_word(img).size == (512, 512)
    assert np.asarray(crop_word(img)).min() == 255
