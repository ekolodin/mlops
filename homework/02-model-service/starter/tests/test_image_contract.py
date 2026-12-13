from io import BytesIO

import pytest
from model import CaptionInput
from PIL import Image
from pydantic import ValidationError


def test_accepts_png_at_pixel_limit():
    buffer = BytesIO()
    Image.new("RGB", (1024, 1024)).save(buffer, format="PNG")
    image = buffer.getvalue()
    assert CaptionInput(image=image).image == image


def test_rejects_valid_gif():
    buffer = BytesIO()
    Image.new("RGB", (8, 8)).save(buffer, format="GIF")
    with pytest.raises(ValidationError, match="Only JPEG and PNG"):
        CaptionInput(image=buffer.getvalue())
