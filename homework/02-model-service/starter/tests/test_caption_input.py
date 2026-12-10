from io import BytesIO

import pytest
from model import CaptionInput
from PIL import Image
from pydantic import ValidationError


def test_png_at_pixel_limit_is_accepted():
    buffer = BytesIO()
    with Image.new("RGB", (1024, 1024)) as image:
        image.save(buffer, format="PNG")

    data = buffer.getvalue()
    assert CaptionInput(image=data).image == data


def test_valid_gif_is_rejected():
    buffer = BytesIO()
    with Image.new("RGB", (8, 8)) as image:
        image.save(buffer, format="GIF")

    with pytest.raises(ValidationError, match="Only JPEG and PNG are supported"):
        CaptionInput(image=buffer.getvalue())
