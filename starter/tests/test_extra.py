from io import BytesIO

import pytest
from PIL import Image
from pydantic import ValidationError

from model import MAX_IMAGE_BYTES, CaptionInput


def test_accepts_exact_pixel_limit():
    """Допустимая граница: ровно 1 048 576 пикселей должно приниматься."""
    out = BytesIO()
    Image.new("RGB", (1024, 1024), "white").save(out, format="PNG")
    data = out.getvalue()

    assert len(data) <= MAX_IMAGE_BYTES
    value = CaptionInput(image=data)
    assert value.image == data


def test_rejects_gif_format():
    """Неверный вход: валидный GIF, но формат не JPEG/PNG."""
    out = BytesIO()
    Image.new("RGB", (16, 16), "red").save(out, format="GIF")

    with pytest.raises(ValidationError, match="Only JPEG and PNG"):
        CaptionInput(image=out.getvalue())
