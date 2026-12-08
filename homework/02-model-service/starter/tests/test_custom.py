from io import BytesIO

import pytest
from model import CaptionInput
from PIL import Image
from pydantic import ValidationError


def test_exact_pixel_limit_accepted():
    out = BytesIO()
    Image.new("RGB", (1024, 1024)).save(out, format="PNG")
    image = out.getvalue()

    value = CaptionInput(image=image)

    assert value.image == image


def test_gif_rejected():
    out = BytesIO()
    Image.new("RGB", (16, 16)).save(out, format="GIF")

    with pytest.raises(ValidationError, match="Only JPEG and PNG are supported"):
        CaptionInput(image=out.getvalue())
