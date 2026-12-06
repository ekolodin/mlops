"""Два интерфейса одной модели. Запуск: python service.py http или grpc."""

import argparse
from contextlib import asynccontextmanager

import base64
import binascii
from concurrent import futures
from model import MAX_IMAGE_BYTES, CaptionInput, ModelRunner

import grpc
import predict_pb2_grpc
import uvicorn
import predict_pb2
from fastapi import FastAPI, HTTPException
from model import MAX_IMAGE_BYTES, ModelRunner
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class HttpCaptionInput(BaseModel):
    """Тело JSON-запроса. После декодирования картинка проходит общую проверку CaptionInput."""

    model_config = ConfigDict(extra="forbid", strict=True)
    # Каждые три байта файла занимают четыре символа base64 (с округлением вверх).
    image_base64: str = Field(min_length=1, max_length=4 * ((MAX_IMAGE_BYTES + 2) // 3))
    max_new_tokens: int | None = Field(default=None, ge=1, le=48)


@asynccontextmanager
async def lifespan(app):
    """Загружает модель один раз при старте HTTP-сервиса."""
    app.state.runner = ModelRunner()
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health():
    """Верните готовность сервиса и версию модели, загруженной при старте."""
    runner = app.state.runner
    return {"ready": True, "model_version": runner.model_version}


@app.post("/predict")
def predict_http(request: HttpCaptionInput):
    """Примите картинку в base64 и верните результат модели. Ошибка входных данных даёт HTTP 422."""
    try:
        image_bytes = base64.b64decode(request.image_base64, validate=True)
    except (binascii.Error, ValueError) as error:
        raise HTTPException(status_code=422, detail="Invalid base64 image") from error
     
    try:
        value = CaptionInput(
            image=image_bytes,
            max_new_tokens=request.max_new_tokens,
        )
    except ValidationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    result = app.state.runner.predict(value, protocol = "http")
    return result


class Predictor(predict_pb2_grpc.PredictorServicer):
    """Обработчик метода, объявленного в predict.proto. В тестах вместо модели получает её замену."""

    def __init__(self, runner):
        self.runner = runner

    def Predict(self, request, context):
        """Возвращает PredictionResponse; неверный ввод отклоняет со статусом INVALID_ARGUMENT."""
        # Отсутствующий лимит и переданный 0 имеют разный смысл для модели.

        # поле image не должно быть пустым, оно доджно быть заданым
        if not request.HasField("image"):
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "image is required")

        # различаем не передали и передали 0
        if request.HasField("max_new_tokens"):
            if request.max_new_tokens == 0:
                context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    "max_new_tokens must be 1..48 or omitted",
                )
            max_new_tokens = request.max_new_tokens
        else:
            max_new_tokens = None

        try:
            value = CaptionInput(image=request.image, max_new_tokens=max_new_tokens)
        except ValidationError as error:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))

        # выхов модели и ответ с 4 полями

        result = self.runner.predict(value, protocol="grpc")
        return predict_pb2.PredictionResponse(
            caption=result["caption"],
            model_version=result["model_version"],
            request_id=result["request_id"],
            image_sha256=result["image_sha256"],
        )
def build_grpc_server(runner):
    """Верните сервер с зарегистрированным Predictor. Порт выбирает вызывающий код."""
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    predict_pb2_grpc.add_PredictorServicer_to_server(Predictor(runner), server)
    return server


def serve_grpc():
    """Загружает модель и принимает запросы до остановки процесса."""
    runner = ModelRunner()
    server = build_grpc_server(runner)
    if not server.add_insecure_port("0.0.0.0:50051"):
        raise RuntimeError("Cannot bind gRPC port 50051")
    server.start()
    print(f"gRPC ready model_version={runner.model_version}", flush=True)
    server.wait_for_termination()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("protocol", choices=["http", "grpc"])
    if parser.parse_args().protocol == "http":
        uvicorn.run(app, host="0.0.0.0", port=8000)
    else:
        serve_grpc()
