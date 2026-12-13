from io import BytesIO

import pytest
from model import CaptionInput
from PIL import Image
from pydantic import ValidationError


def test_accepts_png_at_pixel_limit():
    with BytesIO() as stream:
        Image.new("RGB", (1024, 1024)).save(stream, format="PNG")
        image = stream.getvalue()

    assert CaptionInput(image=image).image == image


def test_rejects_valid_gif():
    with BytesIO() as stream:
        Image.new("RGB", (8, 8)).save(stream, format="GIF")
        image = stream.getvalue()

    with pytest.raises(ValidationError, match="Only JPEG and PNG are supported"):
        CaptionInput(image=image)
