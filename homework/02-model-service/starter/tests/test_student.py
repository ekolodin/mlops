import base64
import hashlib
from io import BytesIO

import grpc
import pytest
from fastapi.testclient import TestClient
from model import MAX_PIXELS
from PIL import Image


class FakeRunner:
    model_version = "fake"

    def __init__(self):
        self.calls = []

    def predict(self, request, *, protocol):
        self.calls.append(request)
        return {
            "caption": "fake caption",
            "model_version": self.model_version,
            "request_id": "fake-id",
            "image_sha256": hashlib.sha256(request.image).hexdigest(),
        }


def make_image(size, fmt):
    buf = BytesIO()
    Image.new("RGB", size, "red").save(buf, format=fmt)
    return buf.getvalue()


def test_http_accepts_exactly_max_pixels(monkeypatch):
    # 1024x1024 == MAX_PIXELS — ещё допустимо, отказ начинается с 1025x1024
    import service

    image = make_image((1024, 1024), "PNG")
    assert 1024 * 1024 == MAX_PIXELS
    runner = FakeRunner()
    monkeypatch.setattr(service, "ModelRunner", lambda: runner)

    with TestClient(service.app) as client:
        body = {"image_base64": base64.b64encode(image).decode(), "max_new_tokens": 48}
        reply = client.post("/predict", json=body)

    assert reply.status_code == 200
    assert runner.calls[0].image == image


def test_grpc_rejects_gif():
    # GIF — нормальная картинка, но не JPEG/PNG: до модели дойти не должна
    import predict_pb2
    import predict_pb2_grpc
    from service import build_grpc_server

    runner = FakeRunner()
    server = build_grpc_server(runner)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    try:
        with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
            stub = predict_pb2_grpc.PredictorStub(channel)
            request = predict_pb2.CaptionRequest(image=make_image((32, 32), "GIF"))
            with pytest.raises(grpc.RpcError) as caught:
                stub.Predict(request, timeout=5)
    finally:
        server.stop(0)

    assert caught.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert runner.calls == []
