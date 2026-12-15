# ДЗ-2. Одна модель, два интерфейса: Docker и gRPC

**Задание:** сервис, который принимает фото и возвращает подпись (SmolVLM-256M-Instruct). Один Docker-образ, два режима — HTTP (FastAPI) и gRPC; подпись на одну и ту же картинку должна совпадать у Python, HTTP и gRPC. Оценка «сдал / не сдал». Условие: [README задания](https://github.com/ekolodin/mlops/tree/main/homework/02-model-service).

## Что сделано (в `starter/`)
- `proto/predict.proto` — поля по контракту (`optional bytes image = 1; optional int32 max_new_tokens = 2`; ответ: caption, model_version, request_id, image_sha256).
- `service.py` — HTTP `GET /health`, `POST /predict` и gRPC `Predict`. Вход любого протокола проходит через общие функции `decode_base64` и `build_input`, которые превращают все ошибки клиента в одно исключение `InvalidInput`; HTTP отображает его в 422, gRPC — в `INVALID_ARGUMENT`. `HasField`: пропущенный лимит → `None` (модель берёт 24), явный 0 отклоняется.
  - PNG с битой контрольной суммой: Pillow бросает `SyntaxError` (не `ValueError`), поэтому `build_input` ловит `(ValueError, SyntaxError, OSError)` → 422 / `INVALID_ARGUMENT` вместо 500 / `UNKNOWN`. (Готовый `model.py` не менялся.)
  - Не-ASCII символы в `image_base64` (например «я»): `b64decode` бросает обычный `ValueError`, а не `binascii.Error`; ловится `ValueError` → 422.
- `Dockerfile` — `python:3.13.12-slim`, зависимости CPU, protobuf-классы генерируются при сборке, `ENTRYPOINT python service.py`, ENV `MODEL_DIR`, `LOG_PATH`, `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`.
- `tests/test_my.py` — два своих теста по заданию:
  1. `test_image_exactly_at_pixel_limit_is_accepted` — граница: PNG 1024×1024 (ровно 1 048 576 пикселей) принимается; ловит ошибку «>=» вместо «>» в лимите пикселей.
  2. `test_gif_is_rejected` — корректный GIF отклоняется («Only JPEG and PNG»); ловит проверку «любая читаемая картинка» без проверки формата.

  Плюс пять дополнительных тестов на ошибки, которые раньше давали бы 500/UNKNOWN: битый CRC у PNG (на уровне `build_input`, HTTP → 422, gRPC → `INVALID_ARGUMENT`) и не-ASCII base64 (уровень функции и HTTP → 422).

## Как запустить (из `starter/`)
```bash
bash run_tools.sh python download_model.py
bash run_tools.sh python -m grpc_tools.protoc -Iproto --python_out=. --grpc_python_out=. proto/predict.proto
bash run_tools.sh pytest -q
docker build -t hw2:model . && docker volume create hw2-logs
bash ../verify_step3.sh   # контейнеры и все проверки шага 3 одним скриптом
```

## Проверка (реальные запуски; полный вывод — `evidence/`)
- **pytest** (`evidence/pytest.txt`): `33 passed` — выданные 26, два обязательных своих и пять дополнительных.
- **/health:** `{"ready":true,"model_version":"smolvlm-256m-7e3e67edbbed-caption-v1"}`; `docker logs hw2-grpc`: `gRPC ready model_version=smolvlm-256m-7e3e67edbbed-caption-v1`.
- **check.py:** `OK: 4 captions × Python/HTTP/gRPC; 6 shared invalid inputs + invalid HTTP base64`.
- **Живые запросы к контейнерам:** HTTP с PNG с битым CRC → `422`; HTTP с `"image_base64": "я"` → `422`; gRPC с PNG с битым CRC → `StatusCode.INVALID_ARGUMENT`.
- **Права на модель:** `OSError: [Errno 30] Read-only file system: '/models/write-probe'`.
- **Общий журнал:** gRPC `request_id=0a8c3adb64d04197a197c99fb861ec60` найден в `/logs/requests.jsonl` внутри HTTP-контейнера и найден снова после `docker rm -f hw2-http hw2-grpc` и повторного запуска HTTP с тем же томом:
  `{"protocol": "grpc", "max_new_tokens": 24, "caption": "In this image we can see two cats on the couch.", "request_id": "0a8c3adb64d04197a197c99fb861ec60", ...}`
- **Без весов:** `FileNotFoundError: Model files missing in /models` / `Application startup failed. Exiting.`

Все выводы целиком: `evidence/pytest.txt`, `evidence/step3.txt`.

## Для защиты (кратко)
- Картинка: HTTP — base64 внутри JSON → `b64decode(validate=True)` → байты; gRPC — байты прямо в protobuf; дальше оба идут в одну и ту же `CaptionInput` и `runner.predict`.
- Нет лимита ≠ 0: `optional` даёт presence, `HasField` отличает «не передан» (модель берёт 24) от явного 0 (невалидно, ge=1).
- Веса — bind mount read-only (неизменяемые данные, общие для контейнеров); журнал — именованный том (данные пишутся и должны пережить контейнеры).

## Использование ИИ
При подготовке работы использовался ИИ-ассистент. Самостоятельно проверены `pytest -q` (33 passed), сборка образа и запуск обоих контейнеров, `check.py` (строка `OK: 4 captions × Python/HTTP/gRPC ...`), `curl /health`, HTTP- и gRPC-запросы с битым PNG и не-ASCII base64 (422 и `INVALID_ARGUMENT`), ошибка записи в каталог модели, сохранность `request_id` в журнале после замены контейнеров и ошибка `Model files missing` без весов.

