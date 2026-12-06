from io import BytesIO
import pytest
from model import MAX_PIXELS, CaptionInput
from PIL import Image
from pydantic import ValidationError

def test_pixel_limit_boundary_accepted():
    """Допустимая граница: ровно MAX_PIXELS (1024×1024) пикселей принимается
    test_pixel_limit проверяет 1025×1024 -чутьь больше -  отказ
    """
    assert MAX_PIXELS == 1024 * 1024  # фиксируем
    out = BytesIO()
    Image.new("RGB", (1024, 1024)).save(out, format="PNG")
    value = CaptionInput(image=out.getvalue())
    assert value.image == out.getvalue()
    assert value.max_new_tokens is None

def test_bmp_format_rejected():
    """Неверный вход: BMP — валидная картинка, но не JPEG/PNG - отказ"""
    out = BytesIO()
    Image.new("RGB", (100, 100)).save(out, format="BMP")
    with pytest.raises(ValidationError, match="JPEG and PNG"):
        CaptionInput(image=out.getvalue())