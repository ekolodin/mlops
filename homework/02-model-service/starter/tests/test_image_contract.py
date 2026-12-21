from io import BytesIO

import pytest
from model import CaptionInput
from PIL import Image
from pydantic import ValidationError


def test_png_at_pixel_limit_preserves_bytes() -> None:
    buffer = BytesIO()
    Image.new("L", (1024, 1024)).save(buffer, format="PNG")
    image = buffer.getvalue()

    assert CaptionInput(image=image).image == image


def test_valid_gif_is_rejected() -> None:
    buffer = BytesIO()
    Image.new("L", (8, 8)).save(buffer, format="GIF")

    with pytest.raises(ValidationError, match="Only JPEG and PNG are supported"):
        CaptionInput(image=buffer.getvalue())
