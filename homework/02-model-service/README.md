# ДЗ-2. Одна модель, два интерфейса: Docker и gRPC

Вам необходимо реализовать сервис, который принимает фотографию и возвращает её описание на английском языке. Модель SmolVLM-256M-Instruct и клиент проверки уже готовы. Ваша задача — запустить HTTP и gRPC из одного Docker-образа и убедиться, что на одну фотографию с одинаковыми параметрами оба сервиса возвращают одинаковую подпись.

**Оценка — сдал / не сдал.**

## Решение и проверка из чистого клона

Нужны Docker с поддержкой Linux-контейнеров, Bash и свободные порты 8000 и 50051. Веса занимают около 518 МБ. Для первой сборки также понадобится место под образ и зависимости PyTorch. Из корня клона выполните в ветке `hw02` следующие команды.

```bash
cd homework/02-model-service/starter
bash run_tools.sh python download_model.py
bash run_tools.sh python -m grpc_tools.protoc -Iproto \
  --python_out=. --grpc_python_out=. proto/predict.proto
bash run_tools.sh pytest -q
docker build -t hw2:model .
docker volume create hw2-logs
```

`run_tools.sh` создаёт сеть `hw2-network`. Для тестов классы Protobuf генерируются в `starter/`, для сервиса — отдельно при сборке образа. Выполняйте остальные команды в том же терминале из `starter/`.

```bash
start_caption_service() {
  docker run -d --name "hw2-$1" --network hw2-network \
    -p "127.0.0.1:$2:$2" \
    --mount "type=bind,source=$PWD/../assets,target=/models,readonly" \
    --mount type=volume,source=hw2-logs,target=/logs \
    hw2:model "$1"
}
start_caption_service http 8000
start_caption_service grpc 50051
curl -fsS --retry 30 --retry-all-errors --retry-delay 1 http://127.0.0.1:8000/health
docker logs hw2-grpc
```

Дождитесь `ready: true` и строки `gRPC ready` в журнале gRPC. Затем запустите клиент.

```bash
bash run_tools.sh python check.py \
  --http http://hw2-http:8000 --grpc hw2-grpc:50051 --report state/responses.json
```

HTTP передаёт изображение строкой Base64 в JSON. В gRPC поле `image` содержит байты файла. Оба обработчика передают исходные байты в `CaptionInput`. Если `max_new_tokens` пропущен, `HasField` в gRPC позволяет передать в модель `None` и получить лимит 24. Явный ноль не проходит проверку диапазона 1–48.

### Проверка хранения данных

Веса доступны обоим контейнерам через bind mount только для чтения. Первая команда должна завершиться ошибкой записи. Журнал хранится в общем именованном томе. Из отчёта выбирается ID первого gRPC-запроса, затем одна и та же запись читается из двух разных HTTP-контейнеров. Команды удаления относятся только к контейнерам, созданным выше.

```bash
docker exec hw2-http python -c 'from pathlib import Path; Path("/models/write-probe").write_text("x")'
request_id=$(docker exec -i hw2-http python -c \
  'import json, sys; print(next(r["request_id"] for r in json.load(sys.stdin) if r["protocol"] == "grpc"))' \
  < state/responses.json)
docker exec hw2-http grep -F "${request_id:?}" /logs/requests.jsonl
docker rm -f hw2-http hw2-grpc
start_caption_service http 8000
docker exec hw2-http grep -F "${request_id:?}" /logs/requests.jsonl
docker rm -f hw2-http
```

Для проверки запуска без весов подмените `/models` пустым временным каталогом в памяти. Сервис должен завершиться с ошибкой до приёма запросов.

```bash
docker run --rm --mount type=tmpfs,target=/models hw2:model http
```

### Дополнительные тесты

В [test_image_contract.py](starter/tests/test_image_contract.py) проверены два случая.

- `test_png_at_pixel_limit_preserves_bytes` проверяет PNG размером 1024 × 1024. Он ловит ошибку `>=` вместо `>` при сравнении с лимитом пикселей и изменение исходных байтов.
- `test_valid_gif_is_rejected` создаёт корректный GIF. Он ловит ситуацию, когда сервис принимает любой формат, который может открыть Pillow, хотя контракт разрешает только JPEG и PNG.

### Что проверено вручную и где использован ИИ

До доработки решения я запускал тесты готовой части, отправлял HTTP-запросы через Swagger UI и вызывал `Predict` из Python. При отладке обнаружил две ошибки. В JSON попадало строковое представление Python `bytes` с префиксом `b`, а gRPC не мог сериализовать словарь как `PredictionResponse`. В рабочей версии клиент передаёт строку Base64, а обработчик gRPC создаёт сообщение Protobuf.

ИИ помог с разбором ошибок, ревью и доработкой обработчиков, подготовил Dockerfile, дополнительные тесты и отчёт, запустил проверки в Docker.

### Результаты проверки в Docker на Linux arm64

Исходные тесты модели прошли отдельно (`9 passed in 14.36s`). Полный запуск `bash run_tools.sh pytest -q` дал одно предупреждение об использовании `httpx` в `TestClient` из Starlette.

```text
............................                                             [100%]
=============================== warnings summary ===============================
../../venv/lib/python3.13/site-packages/fastapi/testclient.py:1
  /venv/lib/python3.13/site-packages/fastapi/testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
    from starlette.testclient import TestClient as TestClient  # noqa

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
28 passed, 1 warning in 17.48s
```

Оба контейнера загрузили одну версию модели. Вывод `/health` и журнала gRPC при старте приведён ниже.

```text
{"ready":true,"model_version":"smolvlm-256m-7e3e67edbbed-caption-v1"}
gRPC ready model_version=smolvlm-256m-7e3e67edbbed-caption-v1
```

`check.py` подтвердил совпадение подписей, версии модели и хеша файла для каждого из четырёх запросов. Все восемь сетевых вызовов получили разные ID.

```text
cats-default: In this image we can see two cats on the couch.
bee-24: In this image there are flowers and plants.
candy-24: In this image we can see a hand with some objects on it.
cats-one-token: In
OK: 4 captions × Python/HTTP/gRPC; 6 shared invalid inputs + invalid HTTP base64
```

При попытке записи в `/models` и запуске с пустым каталогом соответственно получены следующие ошибки.

```text
OSError: [Errno 30] Read-only file system: '/models/write-probe'
FileNotFoundError: Model files missing in /models
ERROR:    Application startup failed. Exiting.
```

Том `hw2-logs` содержал восемь строк до и после замены. Запись gRPC из первого HTTP-контейнера `a25b82f5f986` совпала с записью из нового `c4f8504152e8`.

```text
Before (a25b82f5f986)
{"time": 1797864120.5582647, "protocol": "grpc", "max_new_tokens": 24, "caption": "In this image we can see two cats on the couch.", "model_version": "smolvlm-256m-7e3e67edbbed-caption-v1", "request_id": "18b4a5031f3e46b0b38587b773bd0eb2", "image_sha256": "03e3947df1ec190bbcc1f3cf47e56a5b60f9415be1ba072d1837d49380538b5c"}
After (c4f8504152e8)
{"time": 1797864120.5582647, "protocol": "grpc", "max_new_tokens": 24, "caption": "In this image we can see two cats on the couch.", "model_version": "smolvlm-256m-7e3e67edbbed-caption-v1", "request_id": "18b4a5031f3e46b0b38587b773bd0eb2", "image_sha256": "03e3947df1ec190bbcc1f3cf47e56a5b60f9415be1ba072d1837d49380538b5c"}
```

## Исходное задание

## Зачем мы это делаем

Пока модель вызывают из Python, клиенту нужны её веса и зависимости. Если модель работает в отдельном сервисе, клиенту достаточно отправить фотографию. В этой работе вы проверите, что при переходе от прямого вызова к сетевому запросу модель получает те же байты и выдаёт ту же подпись.

## Что дано и что нужно сделать

| Каталог / файл | Назначение |
|---|---|
| `assets/`, [model.py](starter/model.py) | Контрольные изображения, список файлов модели, готовый код проверки входа и генерации подписи |
| [service.py](starter/service.py) | Реализуйте HTTP-маршруты, метод gRPC и регистрацию обработчика |
| [predict.proto](starter/proto/predict.proto) | Опишите поля запроса и ответа gRPC |
| [Dockerfile](starter/Dockerfile) | Соберите один образ для обоих сервисов |
| [tests/](starter/tests/) | Здесь лежат выданные тесты; сюда же добавьте два своих |
| [check.py](starter/check.py) | Готовый клиент для сравнения Python, HTTP и gRPC |

### В каком порядке работать

| Шаг | Что сделать | Как понять, что можно идти дальше |
|---|---|---|
| Подготовка | Скачать веса и проверить модель | Прошли 9 тестов готовой части |
| 1. Интерфейсы | Описать сообщения, реализовать обработчики и добавить два теста | Проходит полный набор тестов |
| 2. Контейнеры | Собрать образ и запустить HTTP и gRPC | HTTP возвращает `ready: true`, gRPC пишет `gRPC ready` |
| 3. Проверка | Сравнить ответы и проверить хранение данных | Подписи совпадают, журнал переживает замену контейнера, запись в каталог модели запрещена |

## Введение: как фотография попадает в модель

В HTTP-запросе фотография приходит как строка base64 внутри JSON. В gRPC клиент вызывает метод `Predict` и передаёт байты файла в сообщении Protobuf. Файл `.proto` описывает поля этого сообщения. По нему генерируются классы Python, которыми пользуются клиент и сервер.

Например, для `cats.jpg` HTTP-обработчику сначала нужно раскодировать строку. После этого оба обработчика передают одни и те же байты в `CaptionInput` и вызывают модель. Поэтому эталон для сравнения — прямой вызов модели из Python.

### Рабочий пример: проверка модели без сервиса

Скопируйте папку ДЗ целиком и перейдите в `starter/`; рядом с ним должен лежать каталог `assets/`. Все команды ниже выполняйте из `starter/`.

- Скачайте веса (около 518 МБ) и запустите тесты готовой части. Скрипт `run_tools.sh` запускает команды в Docker:

  ```bash
  bash run_tools.sh python download_model.py
  bash run_tools.sh pytest -q tests/test_given.py
  ```

  Должны пройти все 9 тестов из `test_given.py`. Остальные тесты запускайте после реализации контракта и обработчиков.

## Контракт сервиса

| Свойство | Требование |
|---|---|
| Изображение | JPEG или PNG; максимум 1 048 576 байт и 1 048 576 пикселей |
| Лимит `max_new_tokens` | От 1 до 48 включительно; при пропуске поля модель использует 24 |
| Ответ | `caption` — подпись, `model_version` — версия модели, `image_sha256` — хеш исходных байтов, `request_id` — уникальный ID вызова |
| Неверный вход | HTTP возвращает 422, gRPC — `INVALID_ARGUMENT` |

Для gRPC зафиксированы имена, номера и типы полей:

| Сообщение | Поля: номер, тип и имя |
|---|---|
| `CaptionRequest` | 1: `optional bytes image`; 2: `optional int32 max_new_tokens` |
| `PredictionResponse` | 1: `string caption`; 2: `string model_version`; 3: `string request_id`; 4: `string image_sha256` |

## Этапы выполнения

### 1. HTTP и gRPC

Модель уже загружается один раз при запуске каждого сервиса. HTTP-обработчикам она доступна как `app.state.runner`, классу `Predictor` — как `self.runner`.

**HTTP**

- В `GET /health` верните JSON с `ready: true` и версией загруженной модели в поле `model_version`.
- В `POST /predict` декодируйте `image_base64` с проверкой base64. Передайте байты и лимит токенов в `CaptionInput` и верните результат `runner.predict(value, protocol="http")`. При неверной кодировке или недопустимом изображении верните HTTP 422.

**gRPC**

- В [predict.proto](starter/proto/predict.proto) опишите сообщения метода `Predict` по таблице в разделе «Контракт сервиса».
- В `Predict` передайте байты изображения напрямую. Используйте `HasField`, чтобы отличить пропущенный лимит от нуля. Если поле пропущено, передайте в модель `None`; явный ноль отклоните.
- При отсутствии изображения или ошибке валидации верните `INVALID_ARGUMENT`. Для корректного запроса вызовите `runner.predict(value, protocol="grpc")` и верните все четыре поля результата.
- В `build_grpc_server(runner)` создайте сервер с пулом потоков, зарегистрируйте в нём `Predictor` и верните сервер. Выбор порта и запуск уже написаны.

**Тесты**

- Добавьте в `tests/` два теста: один на допустимую границу, другой на неверный вход. Можно проверить `CaptionInput` напрямую или вызвать обработчик. Выберите случаи, которых нет в выданных тестах и `check.py`; смена протокола для того же входа не считается новым случаем.
- Сгенерируйте классы из контракта и запустите все тесты:

  ```bash
  bash run_tools.sh python -m grpc_tools.protoc -Iproto \
    --python_out=. --grpc_python_out=. proto/predict.proto
  bash run_tools.sh pytest -q
  ```

### 2. Запустите оба сервиса

- В [Dockerfile](starter/Dockerfile) используйте базовый образ `python:3.13.12-slim`. Установите зависимости из `requirements.txt` с `--extra-index-url https://download.pytorch.org/whl/cpu`.
- Скопируйте `model.py`, `service.py` и `proto/` в образ. Сгенерируйте классы Protobuf при сборке. Веса и журнал оставьте вне образа.
- Задайте `MODEL_DIR=/models`, `LOG_PATH=/logs/requests.jsonl`, `HF_HUB_OFFLINE=1` и `TRANSFORMERS_OFFLINE=1`. Настройте точку входа `python service.py`, которая принимает аргумент `http` или `grpc`.
- Соберите образ и создайте общий том для журнала:

  ```bash
  docker build -t hw2:model .
  docker volume create hw2-logs
  ```

- Запустите из этого образа два контейнера в сети `hw2-network` (её уже создал `run_tools.sh`). В каждом подключите `../assets` только для чтения, а том `hw2-logs` — для записи:

  ```bash
  docker run -d --name hw2-http --network hw2-network -p 127.0.0.1:8000:8000 \
    --mount type=bind,source="$PWD/../assets",target=/models,readonly \
    --mount type=volume,source=hw2-logs,target=/logs \
    hw2:model http
  docker run -d --name hw2-grpc --network hw2-network -p 127.0.0.1:50051:50051 \
    --mount type=bind,source="$PWD/../assets",target=/models,readonly \
    --mount type=volume,source=hw2-logs,target=/logs \
    hw2:model grpc
  ```

- Проверьте готовность HTTP командой `curl http://127.0.0.1:8000/health`: ожидайте `ready: true` и версию модели. Для gRPC проверьте вывод `docker logs hw2-grpc`: в нём должна появиться строка `gRPC ready`.

### 3. Проверьте результат

- **Ответы модели.** Запустите клиент. Он проверит четыре запроса: для каждого подпись, версия модели и хеш изображения должны совпасть в Python, HTTP и gRPC. У каждого сетевого запроса должен быть свой ID.

  ```bash
  bash run_tools.sh python check.py \
    --http http://hw2-http:8000 --grpc hw2-grpc:50051 --report state/responses.json
  ```

  Ожидаемая последняя строка: `OK: 4 captions × Python/HTTP/gRPC; 6 shared invalid inputs + invalid HTTP base64`.

- **Права на модель.** Попробуйте записать файл в каталог модели. Ожидаемая ошибка — `Read-only file system`:

  ```bash
  docker exec hw2-http python -c \
    'from pathlib import Path; Path("/models/write-probe").write_text("x")'
  ```

- **Общий журнал.** В `state/responses.json` выберите ответ с `"protocol": "grpc"`. Его `request_id` должен быть виден из HTTP-контейнера: проверьте вывод `docker exec hw2-http cat /logs/requests.jsonl`.
- **Сохранность журнала.** Удалите оба контейнера (`docker rm -f hw2-http hw2-grpc`). Повторите команду запуска HTTP из шага 2 с тем же томом и найдите в журнале тот же `request_id`. Затем удалите контейнер командой `docker rm -f hw2-http`, чтобы освободить имя. Том сохранится.
- **Запуск без весов.** Подключите пустой каталог вместо модели. Сервис должен завершиться с ошибкой `Model files missing`:

  ```bash
  empty_dir=$(mktemp -d)
  docker run --rm --mount type=bind,source="$empty_dir",target=/models,readonly hw2:model http
  ```

## Сдача и оценивание

- Пришлите ссылку на репозиторий и хеш коммита. Не добавляйте в Git веса, окружение и сгенерированные Python-файлы.
- В README своего репозитория укажите команды запуска и проверки. Приложите вывод pytest и клиента.
- Приложите обе ошибки из шага 3 и запись журнала с одним и тем же gRPC `request_id` до и после замены контейнеров.
- Укажите, какую ошибку ловит каждый из двух ваших тестов. Если использовали ИИ, напишите, что проверили сами.

**Сдал / не сдал.** Работа сдана, если по вашему README из чистого клона можно запустить оба сервиса, пройти все тесты (включая два ваших) и повторить проверки из шага 3.

На защите объясните, как передаётся изображение, чем отсутствие лимита отличается от нуля и почему для весов и журнала выбраны разные способы хранения.

## Источники

- [gRPC на Python: от файла .proto до работающего сервера](https://grpc.io/docs/languages/python/basics/).
- [Docker: чем bind mount отличается от тома](https://docs.docker.com/engine/storage/).
- [Карточка модели SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct).
