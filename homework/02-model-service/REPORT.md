# ДЗ-2: отчёт

Реализованы HTTP и gRPC интерфейсы одной модели SmolVLM-256M-Instruct, общая проверка входа и единый Docker-образ. Ревизия и SHA-256 файлов модели зафиксированы в `assets/manifest.json`. Веса загружаются отдельно и в Git не входят.

## Среда

Проверка: Windows с WSL2 `DockerBuild` (Linux x86_64), Docker Engine 29.1.3, базовый образ `python:3.13.12-slim`, PyTorch 2.10.0+cpu. Полный список версий — `starter/requirements.txt`.

## Запуск из чистого клона

Ниже команды Linux/WSL из `homework/02-model-service/starter`. В примере используются Docker-сеть `hw2-network` и том `hw2-logs`.

```bash
docker build -t hw2:model .
docker network inspect hw2-network >/dev/null 2>&1 || docker network create hw2-network
docker volume create hw2-logs

# Загрузить веса фиксированной ревизии и проверить их хеши.
docker run --rm --entrypoint python \
  -e HF_HUB_OFFLINE=0 -e TRANSFORMERS_OFFLINE=0 -e HF_HUB_DISABLE_XET=1 \
  -v "$PWD/..:/homework" -w /homework/starter hw2:model download_model.py

# Тесты: MODEL_DIR указывает на каталог с манифестом и весами.
docker run --rm --entrypoint sh -e MODEL_DIR=/homework/assets \
  -v "$PWD/..:/homework" -w /homework/starter hw2:model -c \
  'python -m grpc_tools.protoc -Iproto --python_out=. --grpc_python_out=. proto/predict.proto && pip install pytest==9.1.1 && python -m pytest -q'

docker run -d --name hw2-http --network hw2-network -p 127.0.0.1:8000:8000 \
  --mount type=bind,source="$PWD/../assets",target=/models,readonly \
  --mount type=volume,source=hw2-logs,target=/logs hw2:model http
docker run -d --name hw2-grpc --network hw2-network -p 127.0.0.1:50051:50051 \
  --mount type=bind,source="$PWD/../assets",target=/models,readonly \
  --mount type=volume,source=hw2-logs,target=/logs hw2:model grpc

# Дождаться готовности каждого сервиса.
curl http://127.0.0.1:8000/health
docker logs hw2-grpc

docker run --rm --network hw2-network --entrypoint python \
  -e MODEL_DIR=/homework/assets -v "$PWD/..:/homework" -w /homework/starter \
  hw2:model check.py --http http://hw2-http:8000 --grpc hw2-grpc:50051 \
  --report state/responses.json
```

Сгенерированные файлы protobuf, веса и `state/` не добавляются в Git. Чтобы повторно запускать команды с теми же именами контейнеров, сначала завершите предыдущие контейнеры.

## Результаты

- Скачанные файлы прошли проверку всех SHA-256 из манифеста: `Model download OK; all SHA-256 match`.
- `pytest`: **28 passed, 1 warning** (предупреждение Starlette о тестовом клиенте).
- HTTP `/health`: `{"ready":true,"model_version":"smolvlm-256m-7e3e67edbbed-caption-v1"}`; журнал gRPC сообщил `gRPC ready` с той же версией.
- Приёмочный клиент: `OK: 4 captions × Python/HTTP/gRPC; 6 shared invalid inputs + invalid HTTP base64`. Подписи, версии и хеши совпали, идентификаторы запросов уникальны.
- Попытка записи `/models/write-probe` внутри HTTP-контейнера дала `OSError: [Errno 30] Read-only file system`.
- Запуск HTTP с пустым каталогом в `/models` завершился с `FileNotFoundError: Model files missing in /models`.
- gRPC-запись с `request_id=294332f5d836456f85e44541925bc4c0` была видна из HTTP-контейнера до и после удаления обоих контейнеров и создания нового HTTP-контейнера с прежним томом `hw2-logs`.

Запись до и после пересоздания контейнеров:

```json
{"time":1796751090.3534296,"protocol":"grpc","max_new_tokens":24,"caption":"In this image we can see two cats on the couch.","model_version":"smolvlm-256m-7e3e67edbbed-caption-v1","request_id":"294332f5d836456f85e44541925bc4c0","image_sha256":"03e3947df1ec190bbcc1f3cf47e56a5b60f9415be1ba072d1837d49380538b5c"}
```

Для воспроизведения последних проверок:

```bash
docker exec hw2-http python -c 'from pathlib import Path; Path("/models/write-probe").write_text("x")'
# Должна быть ошибка Read-only file system.

# Выберите gRPC request_id из state/responses.json и найдите его в журнале:
docker exec hw2-http cat /logs/requests.jsonl
docker rm -f hw2-http hw2-grpc
docker run -d --name hw2-http --network hw2-network -p 127.0.0.1:8000:8000 \
  --mount type=bind,source="$PWD/../assets",target=/models,readonly \
  --mount type=volume,source=hw2-logs,target=/logs hw2:model http
docker exec hw2-http cat /logs/requests.jsonl

empty_dir=$(mktemp -d)
docker run --rm --mount type=bind,source="$empty_dir",target=/models,readonly hw2:model http
# Должна быть ошибка Model files missing.
```

## Контракт и тесты

HTTP декодирует base64 со строгой проверкой; gRPC принимает исходные байты. Оба передают данные в `CaptionInput`. В protobuf поля запроса `optional`, поэтому `HasField` отличает отсутствие лимита (модель использует 24) от явного нуля (ошибка). Неверные входы возвращают HTTP 422 или gRPC `INVALID_ARGUMENT`.

Два дополнительных теста находятся в `starter/tests/test_student.py`: PNG ровно на лимите 1024×1024 пикселей ловит ошибочное применение `>=` вместо `>`; корректный GIF ловит отсутствие проверки разрешённого формата. Веса подключены read-only через bind mount, а журнал — через общий именованный том, сохраняющийся после замены контейнеров.

При реализации использовался ИИ. Автоматически выполнены описанные выше тесты и проверки; что именно обучающийся проверил и может объяснить самостоятельно, следует указать перед сдачей.
