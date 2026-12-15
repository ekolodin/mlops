"""Два интерфейса одной модели. Запуск: python service.py http или grpc.

Оба интерфейса сводятся к одной цепочке: «сырой вход протокола» -> build_input() -> runner.predict().
Все ошибки неверного входа превращаются в одно исключение InvalidInput, а дальше каждый протокол
отображает его в свой статус: HTTP 422 или gRPC INVALID_ARGUMENT.
"""

import argparse
import base64
from concurrent import futures
from contextlib import asynccontextmanager

import grpc
import predict_pb2
import predict_pb2_grpc
import uvicorn
from fastapi import FastAPI, HTTPException
from model import MAX_IMAGE_BYTES, CaptionInput, ModelRunner
from pydantic import BaseModel, ConfigDict, Field

HTTP_PORT = 8000
GRPC_PORT = 50051
GRPC_WORKERS = 4
RESPONSE_FIELDS = ("caption", "model_version", "request_id", "image_sha256")


class InvalidInput(ValueError):
    """Вход не прошёл проверку. Единая ошибка для HTTP и gRPC."""


def decode_base64(text):
    """Раскодирует base64 строго (без мусорных символов).

    Для не-ASCII символов (например «я») b64decode бросает обычный ValueError, а не binascii.Error,
    поэтому ловим базовый ValueError: им же является binascii.Error.
    """
    try:
        return base64.b64decode(text, validate=True)
    except ValueError as error:
        raise InvalidInput(f"Invalid base64: {error}") from error


def build_input(image, max_new_tokens):
    """Собирает CaptionInput из байт файла и необязательного лимита токенов.

    Кроме ValidationError (это ValueError) Pillow на PNG с битой контрольной суммой CRC бросает
    SyntaxError («broken PNG file»), а на обрезанных файлах - OSError. Все такие случаи - это
    неверная картинка клиента, а не сбой сервера.
    """
    try:
        return CaptionInput(image=image, max_new_tokens=max_new_tokens)
    except (ValueError, SyntaxError, OSError) as error:
        raise InvalidInput(str(error)) from error


# ---------------------------------------------------------------- HTTP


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
    """Сервис готов, когда lifespan уже загрузил модель; возвращаем её версию."""
    return {"ready": True, "model_version": app.state.runner.model_version}


@app.post("/predict")
def predict_http(request: HttpCaptionInput):
    """Подпись к картинке из JSON. Неверный base64 или неверная картинка -> HTTP 422."""
    try:
        value = build_input(decode_base64(request.image_base64), request.max_new_tokens)
    except InvalidInput as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return app.state.runner.predict(value, protocol="http")


# ---------------------------------------------------------------- gRPC


class Predictor(predict_pb2_grpc.PredictorServicer):
    """Обработчик метода Predict из predict.proto. В тестах вместо модели получает её замену."""

    def __init__(self, runner):
        self.runner = runner

    def Predict(self, request, context):
        """Подпись к картинке из protobuf. Неверный вход -> статус INVALID_ARGUMENT."""
        if not request.HasField("image"):
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "image is required")
        # HasField отличает «лимит не передан» (None -> модель возьмёт 24) от явного 0 (он невалиден).
        tokens = request.max_new_tokens if request.HasField("max_new_tokens") else None
        try:
            value = build_input(request.image, tokens)
        except InvalidInput as error:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))
        result = self.runner.predict(value, protocol="grpc")
        return predict_pb2.PredictionResponse(**{key: result[key] for key in RESPONSE_FIELDS})


def build_grpc_server(runner):
    """Сервер с пулом потоков и зарегистрированным Predictor. Порт выбирает вызывающий код."""
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=GRPC_WORKERS))
    predict_pb2_grpc.add_PredictorServicer_to_server(Predictor(runner), server)
    return server


def serve_grpc():
    """Загружает модель и принимает запросы до остановки процесса."""
    runner = ModelRunner()
    server = build_grpc_server(runner)
    if not server.add_insecure_port(f"0.0.0.0:{GRPC_PORT}"):
        raise RuntimeError(f"Cannot bind gRPC port {GRPC_PORT}")
    server.start()
    print(f"gRPC ready model_version={runner.model_version}", flush=True)
    server.wait_for_termination()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("protocol", choices=["http", "grpc"])
    if parser.parse_args().protocol == "http":
        uvicorn.run(app, host="0.0.0.0", port=HTTP_PORT)
    else:
        serve_grpc()
