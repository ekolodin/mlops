"""Свои тесты на CaptionInput и обработчики (без весов и без сети)."""

import base64
import zlib
from io import BytesIO

import grpc
import pytest
from model import CaptionInput
from PIL import Image
from pydantic import ValidationError
from service import InvalidInput, build_input, decode_base64
from test_service import http, rpc  # noqa: F401  (фикстуры HTTP/gRPC с подменой модели)


def _image_bytes(size, fmt):
    out = BytesIO()
    Image.new("RGB", size).save(out, format=fmt)
    return out.getvalue()


# ----- Два обязательных теста -----


def test_image_exactly_at_pixel_limit_is_accepted():
    """Граница: 1024x1024 = ровно 1 048 576 пикселей. Ловит ошибку '>=' вместо '>' в проверке лимита."""
    value = CaptionInput(image=_image_bytes((1024, 1024), "PNG"), max_new_tokens=48)
    assert value.max_new_tokens == 48


def test_gif_is_rejected():
    """Неверный вход: корректный GIF-файл, но формат не JPEG/PNG. Ловит проверку 'любая валидная картинка'."""
    with pytest.raises(ValidationError, match="JPEG and PNG"):
        CaptionInput(image=_image_bytes((8, 8), "GIF"))


# ----- Дополнительные тесты: раньше такие входы давали HTTP 500 / gRPC UNKNOWN -----


def _png_with_broken_crc():
    """Корректный PNG, у которого испорчена контрольная сумма чанка IDAT."""
    data = bytearray(_image_bytes((16, 16), "PNG"))
    idat = data.index(b"IDAT")
    length = int.from_bytes(data[idat - 4 : idat], "big")
    crc_at = idat + 4 + length
    data[crc_at] ^= 0xFF
    assert zlib.crc32(bytes(data[idat : idat + 4 + length])) != int.from_bytes(data[crc_at : crc_at + 4], "big")
    return bytes(data)


def test_png_with_broken_crc_is_invalid_input():
    """Pillow бросает на таком PNG SyntaxError (не ValueError): build_input должен вернуть InvalidInput."""
    with pytest.raises(InvalidInput):
        build_input(_png_with_broken_crc(), None)


def test_http_broken_crc_png_returns_422(http):  # noqa: F811
    client, _ = http
    body = {"image_base64": base64.b64encode(_png_with_broken_crc()).decode()}
    assert client.post("/predict", json=body).status_code == 422


def test_grpc_broken_crc_png_returns_invalid_argument(rpc):  # noqa: F811
    import predict_pb2

    stub, _ = rpc
    with pytest.raises(grpc.RpcError) as caught:
        stub.Predict(predict_pb2.CaptionRequest(image=_png_with_broken_crc()), timeout=5)
    assert caught.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_non_ascii_base64_is_invalid_input():
    """b64decode на строке с «я» бросает ValueError (не binascii.Error): должен быть InvalidInput."""
    with pytest.raises(InvalidInput):
        decode_base64("яяяя")


def test_http_non_ascii_base64_returns_422(http):  # noqa: F811
    client, _ = http
    assert client.post("/predict", json={"image_base64": "я"}).status_code == 422
