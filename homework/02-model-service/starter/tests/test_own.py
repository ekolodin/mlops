from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from model import CaptionInput
from PIL import Image
from pydantic import ValidationError


def png(width, height):
    buffer = BytesIO()
    Image.new("RGB", (width, height), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def test_image_with_max_pixels_is_accepted():
    image = png(1024, 1024)
    assert CaptionInput(image=image).image == image
    with pytest.raises(ValidationError):
        CaptionInput(image=png(1024, 1025))


class FakeRunner:
    model_version = "fake"

    def predict(self, request, *, protocol):
        raise AssertionError("model should not be called")


def test_http_base64_with_bad_padding(monkeypatch):
    import service

    monkeypatch.setattr(service, "ModelRunner", FakeRunner)
    with TestClient(service.app) as client:
        reply = client.post("/predict", json={"image_base64": "abc"})
    assert reply.status_code == 422
