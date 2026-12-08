"""Additional boundary and invalid-input tests for the shared image contract."""

from io import BytesIO

import pytest
from PIL import Image
from pydantic import ValidationError

from model import CaptionInput


def image_bytes(image_format, size):
    buffer = BytesIO()
    Image.new("RGB", size).save(buffer, format=image_format)
    return buffer.getvalue()


def test_image_at_pixel_limit_is_accepted():
    image = image_bytes("PNG", (1024, 1024))
    assert CaptionInput(image=image).image == image


def test_valid_gif_is_rejected():
    with pytest.raises(ValidationError, match="Only JPEG and PNG"):
        CaptionInput(image=image_bytes("GIF", (2, 2)))
