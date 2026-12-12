from io import BytesIO

import pytest
from model import MAX_PIXELS, CaptionInput
from PIL import Image
from pydantic import ValidationError


def test_pixel_limit_boundary_accepted():
    out = BytesIO()
    Image.new("RGB", (1024, 1024)).save(out, format="PNG")
    assert 1024 * 1024 == MAX_PIXELS
    assert CaptionInput(image=out.getvalue()).image == out.getvalue()


def test_gif_rejected():
    out = BytesIO()
    Image.new("RGB", (8, 8)).save(out, format="GIF")
    with pytest.raises(ValidationError, match="Only JPEG and PNG"):
        CaptionInput(image=out.getvalue())
