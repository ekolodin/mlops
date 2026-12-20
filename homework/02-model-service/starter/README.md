# ДЗ-2: модель как сервис (HTTP + gRPC в одном образе)

Меркулов Святослав, М13-601. Ветка `hw02`.

Проверено: Windows 11 + Docker Desktop (Linux engine, x86_64), Git Bash.
На macOS/Linux команды те же. В Git Bash на Windows нужно `export MSYS_NO_PATHCONV=1`,
а в `source=` для bind mount — Windows-путь (`$(cd ../assets && pwd -W)`).

## Что сделано

- `proto/predict.proto` — `CaptionRequest` (`optional bytes image = 1`, `optional int32 max_new_tokens = 2`)
  и `PredictionResponse` (4 строковых поля по контракту).
- `service.py` — `/health`, `/predict` (base64 с `validate=True` → `CaptionInput` → модель, ошибки → 422),
  `Predictor.Predict` (`HasField` для обоих полей, ошибки → `INVALID_ARGUMENT`), `build_grpc_server`.
- `Dockerfile` — `python:3.13.12-slim`, зависимости из `requirements.txt` с CPU-индексом PyTorch,
  классы Protobuf генерируются при сборке, запуск не от root.
- `tests/test_student.py` — два своих теста (см. ниже).

## Запуск из чистого клона

Все команды — из `homework/02-model-service/starter/`.

```bash
# веса (~518 МБ) в ../assets/model, тесты готовой части
bash run_tools.sh python download_model.py
bash run_tools.sh pytest -q tests/test_given.py

# классы gRPC и все тесты
bash run_tools.sh python -m grpc_tools.protoc -Iproto \
  --python_out=. --grpc_python_out=. proto/predict.proto
bash run_tools.sh pytest -q

# образ, том и два контейнера
docker build -t hw2:model .
docker volume create hw2-logs
docker run -d --name hw2-http --network hw2-network -p 127.0.0.1:8000:8000 \
  --mount type=bind,source="$PWD/../assets",target=/models,readonly \
  --mount type=volume,source=hw2-logs,target=/logs \
  hw2:model http
docker run -d --name hw2-grpc --network hw2-network -p 127.0.0.1:50051:50051 \
  --mount type=bind,source="$PWD/../assets",target=/models,readonly \
  --mount type=volume,source=hw2-logs,target=/logs \
  hw2:model grpc

curl http://127.0.0.1:8000/health
docker logs hw2-grpc
```

```text
{"ready":true,"model_version":"smolvlm-256m-7e3e67edbbed-caption-v1"}
gRPC ready model_version=smolvlm-256m-7e3e67edbbed-caption-v1
```

## Результаты

### pytest

```text
$ bash run_tools.sh pytest -q
............................                                             [100%]
28 passed, 1 warning in 15.11s
```

9 тестов готовой части + 17 контрактных тестов HTTP/gRPC + 2 своих.
Warning — `StarletteDeprecationWarning` из `fastapi.testclient`, к решению не относится.

### Клиент проверки

```text
$ bash run_tools.sh python check.py \
    --http http://hw2-http:8000 --grpc hw2-grpc:50051 --report state/responses.json
cats-default: In this image we can see two cats on the couch.
bee-24: In this image there are flowers and plants.
candy-24: In this image we can see a hand with some objects on it.
cats-one-token: In
OK: 4 captions × Python/HTTP/gRPC; 6 shared invalid inputs + invalid HTTP base64
```

### Запись в каталог модели

```text
$ docker exec hw2-http python -c \
    'from pathlib import Path; Path("/models/write-probe").write_text("x")'
...
OSError: [Errno 30] Read-only file system: '/models/write-probe'
```

### Общий журнал и его сохранность

gRPC-ответ из `state/responses.json`: `request_id = 1f04c63d80074c2cabca107253bc3b05`.

До замены контейнеров — читаем журнал из HTTP-контейнера:

```text
$ docker exec hw2-http cat /logs/requests.jsonl | grep 1f04c63d80074c2cabca107253bc3b05
{"time": 1796156718.3933318, "protocol": "grpc", "max_new_tokens": 24, "caption": "In this image we can see two cats on the couch.", "model_version": "smolvlm-256m-7e3e67edbbed-caption-v1", "request_id": "1f04c63d80074c2cabca107253bc3b05", "image_sha256": "03e3947df1ec190bbcc1f3cf47e56a5b60f9415be1ba072d1837d49380538b5c"}
```

После `docker rm -f hw2-http hw2-grpc` и повторного запуска `hw2-http` с тем же томом:

```text
$ docker exec hw2-http cat /logs/requests.jsonl | grep 1f04c63d80074c2cabca107253bc3b05
{"time": 1796156718.3933318, "protocol": "grpc", "max_new_tokens": 24, "caption": "In this image we can see two cats on the couch.", "model_version": "smolvlm-256m-7e3e67edbbed-caption-v1", "request_id": "1f04c63d80074c2cabca107253bc3b05", "image_sha256": "03e3947df1ec190bbcc1f3cf47e56a5b60f9415be1ba072d1837d49380538b5c"}
$ docker rm -f hw2-http
```

### Запуск без весов

```text
$ empty_dir=$(mktemp -d)
$ docker run --rm --mount type=bind,source="$empty_dir",target=/models,readonly hw2:model http
INFO:     Waiting for application startup.
...
FileNotFoundError: Model files missing in /models
ERROR:    Application startup failed. Exiting.
```

Код выхода контейнера — 3.

## Свои тесты

| Тест | Случай | Какую ошибку ловит |
|---|---|---|
| `test_http_accepts_exactly_max_pixels` | PNG 1024×1024 = ровно `MAX_PIXELS`, `max_new_tokens=48`, через HTTP | Сравнение `>=` вместо `>` в лимите пикселей: допустимая картинка получила бы 422. Выданный тест проверяет только 1025×1024 |
| `test_grpc_rejects_gif` | Корректный GIF через gRPC | Обработчик, который не прогоняет байты через `CaptionInput`: картинка не JPEG/PNG дошла бы до модели. Ждём `INVALID_ARGUMENT` и ни одного вызова модели |

Проверил, что тесты действительно ловят эти ошибки: временно заменил `>` на `>=` в `model.py`,
затем в `Predict` подменил `CaptionInput(...)` на `CaptionInput.model_construct(...)` (без проверки).
В каждом случае падал ровно соответствующий тест, после возврата кода — оба проходят.

## Вопросы к защите

- **Как передаётся изображение.** В HTTP — строкой base64 в JSON (сервер декодирует её с `validate=True`,
  мусорные символы дают 422). В gRPC — сырыми байтами в поле `bytes` сообщения Protobuf, без base64.
  Дальше оба пути одинаковы: байты → `CaptionInput` → `runner.predict`, поэтому хеш и подпись совпадают.
- **Отсутствие лимита и ноль.** В proto3 у обычного `int32` нет признака присутствия: не переданное поле
  читается как 0. Поэтому поле объявлено `optional`, и `HasField` отличает «не передано» (→ `None`,
  модель берёт 24) от явного 0 (→ ошибка проверки, `INVALID_ARGUMENT`). В HTTP то же даёт `null`/отсутствие ключа.
- **Почему веса и журнал хранятся по-разному.** Веса — большие, готовые, общие для всех контейнеров и
  не должны меняться: bind mount с хоста только для чтения, в образ не попадают, контейнер их не испортит.
  Журнал — данные, которые пишут сервисы: именованный том Docker, общий для обоих контейнеров
  и переживающий их удаление.

## ИИ

Использовал Claude Code для написания кода и черновика README. Сам проверил: прогнал все тесты,
клиент проверки и все проверки шага 3 (выводы выше — реальные), убедился через намеренные поломки,
что свои тесты падают на нужных ошибках.
