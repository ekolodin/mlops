from io import BytesIO

import pytest
from PIL import Image
from pydantic import ValidationError

from model import CaptionInput


def test_exact_pixel_limit():
    buffer = BytesIO()
    Image.new("RGB", (1024, 1024)).save(buffer, format="PNG")
    image = buffer.getvalue()

    result = CaptionInput(image=image)

    assert result.image == image


def test_unsupported_gif():
    buffer = BytesIO()
    Image.new("RGB", (100, 100)).save(buffer, format="GIF")

    with pytest.raises(ValidationError, match="Only JPEG and PNG"):
        CaptionInput(image=buffer.getvalue())