# ДЗ-2. Сервис описания изображений: HTTP и gRPC

В этом задании я собрала сервис, который принимает JPEG или PNG и возвращает описание на английском языке с помощью SmolVLM-256M-Instruct. Для него сделала два интерфейса — HTTP и gRPC — и запустила их в отдельных контейнерах из одного Docker-образа. После запуска проверила, что для одинаковых изображений и параметров оба интерфейса возвращают тот же результат, что и прямой вызов модели из Python.

За основу взяла готовые `model.py`, клиент `check.py`, контрольные изображения и манифест модели. Дополнила обработчики в [service.py](starter/service.py), описала контракт [predict.proto](starter/proto/predict.proto), подготовила [Dockerfile](starter/Dockerfile) и добавила два своих теста в [test_my.py](starter/tests/test_my.py). Ниже описала, что сделала на каждом шаге и как повторить проверки.

## Подготовка из чистого клона

Я работала в Windows через Git Bash и Docker Desktop с Linux-контейнерами. Для повторения нужны работающий Docker, Bash и доступ к сети для первоначального скачивания образов, зависимостей и весов модели (около 518 МБ). Устанавливать Python локально не нужно: инструменты запускаются через `run_tools.sh` в Docker.

После клонирования репозитория из его корня перейдите в каталог решения:

```bash
cd homework/02-model-service/starter
```

Все дальнейшие команды выполняются из `starter/` в одном Bash-терминале. Рядом находится каталог `assets/` с контрольными изображениями и манифестом.

В Windows / Git Bash перед командами установите:

```bash
export MSYS_NO_PATHCONV=1
```

При первом запуске я столкнулась с тем, что Git Bash преобразовывал `/logs` в `C:/Program Files/Git/logs`, из-за чего Docker не мог подключить том. Настройка выше отключает это преобразование. Её нужно задать и в текущем терминале: настройка внутри `run_tools.sh` не действует на последующие ручные Docker-команды.

Скачайте веса и сгенерируйте Python-классы Protobuf:

```bash
bash run_tools.sh python download_model.py
bash run_tools.sh python -m grpc_tools.protoc -Iproto \
  --python_out=. --grpc_python_out=. proto/predict.proto
```

Скрипт загрузки проверяет SHA-256 файлов по манифесту. `run_tools.sh` создаёт сеть `hw2-network` и устанавливает зависимости в отдельный том `hw2-tools-env`. Веса, окружение и сгенерированные `*_pb2.py` / `*_pb2_grpc.py` исключены из Git и создаются при подготовке.

## Шаг 1. Реализация HTTP, gRPC и тестов

Сначала я добавила два HTTP-маршрута:

- `GET /health` возвращает готовность и версию загруженной модели.
- `POST /predict` принимает `image_base64`, декодирует его с проверкой base64 и передаёт байты и `max_new_tokens` в общую модель входных данных `CaptionInput`. Ошибочный ввод возвращает HTTP 422.

После этого реализовала метод `Predict` для gRPC. Здесь изображение передаётся сразу как `bytes`, без base64. Для проверки наличия полей использовала `HasField`: если `max_new_tokens` не передан, в модель поступает `None` и используется значение 24. Явный ноль отклоняется. При неверном вводе возвращается `INVALID_ARGUMENT`. Затем зарегистрировала обработчик в сервере с пулом потоков.

Оба интерфейса вызывают один и тот же `ModelRunner`, указывая протокол для журнала. Модель загружается один раз при старте каждого сервиса.

| Параметр | Реализованный контракт |
|---|---|
| Изображение | JPEG или PNG, не более 1 048 576 байт и 1 048 576 пикселей |
| `max_new_tokens` | От 1 до 48 включительно; при отсутствии — 24 |
| Ответ | `caption`, `model_version`, `request_id`, `image_sha256` |
| gRPC-запрос | `optional bytes image = 1`, `optional int32 max_new_tokens = 2` |
| gRPC-ответ | Строки: `caption = 1`, `model_version = 2`, `request_id = 3`, `image_sha256 = 4` |

### Проверка тестами

После реализации обработчиков и добавления своих тестов я запустила весь набор. Повторить запуск можно командой:

```bash
bash run_tools.sh pytest -q
```

У меня получился следующий результат:

```text
28 passed, 1 warning in 33.17s
```

Полный [вывод pytest](starter/evidence/pytest.txt) сохранила отдельно. Все 28 тестов прошли; осталось одно предупреждение об использовании httpx в Starlette TestClient.

### Что проверяют собственные тесты

Я выбрала два случая: точную допустимую границу размера изображения и корректную картинку в неподдерживаемом формате.

| Тест | Случай и ошибка, которую он ловит |
|---|---|
| `test_pixel_limit_boundary_accepted` | Принимается PNG размером 1024 × 1024 — ровно 1 048 576 пикселей. Ловит ошибочное отклонение допустимой границы, например при использовании `>=` вместо `>` в проверке превышения лимита. |
| `test_bmp_format_rejected` | Корректное BMP-изображение отклоняется с ошибкой валидации формата. Ловит отсутствие ограничения JPEG/PNG, когда любое декодируемое изображение ошибочно принимается. |

Эти случаи отсутствуют в выданных тестах и `check.py`: в готовых проверках есть превышение лимита пикселей, но нет точной границы и корректного BMP.

## Шаг 2. Сборка и запуск контейнеров

Для сборки я использовала базовый образ `python:3.13.12-slim`. В Dockerfile добавила установку зависимостей из `requirements.txt` с CPU-индексом PyTorch, копирование кода и контракта, а затем генерацию классов Protobuf. Точкой входа сделала `python service.py`: аргумент `http` или `grpc` выбирает нужный интерфейс.

В образе задала `MODEL_DIR=/models`, `LOG_PATH=/logs/requests.jsonl`, `HF_HUB_OFFLINE=1` и `TRANSFORMERS_OFFLINE=1`. Веса оставила снаружи и подключила через bind mount только для чтения. Для журнала использовала общий именованный том `hw2-logs`, чтобы оба контейнера могли писать в него, а записи сохранялись после удаления контейнеров.

Соберите образ и создайте том:

```bash
docker build -t hw2:model .
docker volume create hw2-logs
```

Запустите оба сервиса. Имена `hw2-http` и `hw2-grpc` должны быть свободны; сеть уже создана на этапе подготовки.

```bash
docker run -d --name hw2-http --network hw2-network -p 127.0.0.1:8000:8000 \
  --mount "type=bind,source=$PWD/../assets,target=/models,readonly" \
  --mount type=volume,source=hw2-logs,target=/logs \
  hw2:model http

docker run -d --name hw2-grpc --network hw2-network -p 127.0.0.1:50051:50051 \
  --mount "type=bind,source=$PWD/../assets,target=/models,readonly" \
  --mount type=volume,source=hw2-logs,target=/logs \
  hw2:model grpc
```

Дождитесь загрузки модели и проверьте готовность:

```bash
curl http://127.0.0.1:8000/health
docker logs hw2-grpc
```

После загрузки модели я получила такие ответы:

```text
{"ready":true,"model_version":"smolvlm-256m-7e3e67edbbed-caption-v1"}
gRPC ready model_version=smolvlm-256m-7e3e67edbbed-caption-v1
```

Если сервис ещё загружается, повторите проверку после окончания старта.

## Шаг 3. Проверка ответов и хранения данных

### 3.1. Совпадение Python, HTTP и gRPC

Когда оба сервиса были готовы, запускаем выданный клиент:

```bash
bash run_tools.sh python check.py \
  --http http://hw2-http:8000 --grpc hw2-grpc:50051 --report state/responses.json
```

Клиент сравнивает подпись, версию модели и хеш изображения в четырёх случаях, проверяет уникальность сетевых `request_id`, шесть общих неверных входов и некорректный HTTP base64.

Все проверки клиента прошли. Его [полный вывод](starter/evidence/check.txt) сохранила в `evidence/`:

```text
cats-default: In this image we can see two cats on the couch.
bee-24: In this image there are flowers and plants.
candy-24: In this image we can see a hand with some objects on it.
cats-one-token: In
OK: 4 captions × Python/HTTP/gRPC; 6 shared invalid inputs + invalid HTTP base64
```

Файл `state/responses.json` создаётся при проверке и содержит сетевые ответы. Каталог `state/` исключён из Git.

### 3.2. Запрет записи в каталог модели

Затем я попробовала создать файл в `/models` из HTTP-контейнера:

```bash
docker exec hw2-http python -c \
  'from pathlib import Path; Path("/models/write-probe").write_text("x")'
```

Запись завершилась ожидаемой ошибкой. Полный traceback сохранила в [readonly.txt](starter/evidence/readonly.txt):

```text
OSError: [Errno 30] Read-only file system: '/models/write-probe'
```

Ненулевой код завершения этой команды ожидаем: он подтверждает запрет записи.

### 3.3. Общий журнал и его сохранность

Для этой проверки я выбрала ID одного gRPC-запроса и нашла его в журнале через HTTP-контейнер. После этого удалила оба контейнера, заново запустила HTTP с тем же томом и проверила, что запись осталась.

Для нового запуска выберите первый gRPC `request_id` из созданного отчёта. Следующая команда читает отчёт через Python внутри контейнера, локальный Python не нужен:

```bash
request_id=$(docker exec -i hw2-http python -c \
  'import json, sys; print(next(r["request_id"] for r in json.load(sys.stdin) if r["protocol"] == "grpc"))' \
  < state/responses.json)
echo "$request_id"

mkdir -p state/verification
docker exec hw2-http cat /logs/requests.jsonl > state/verification/log-before.txt
grep -F "$request_id" state/verification/log-before.txt
```

Найденная gRPC-запись прочитана из HTTP-контейнера, что подтверждает общий журнал. Теперь удалите оба контейнера и создайте новый HTTP-контейнер с тем же томом:

```bash
docker rm -f hw2-http hw2-grpc

docker run -d --name hw2-http --network hw2-network -p 127.0.0.1:8000:8000 \
  --mount "type=bind,source=$PWD/../assets,target=/models,readonly" \
  --mount type=volume,source=hw2-logs,target=/logs \
  hw2:model http

docker exec hw2-http cat /logs/requests.jsonl > state/verification/log-after.txt
grep -F "$request_id" state/verification/log-after.txt
```

В обоих выводах должна быть запись с выбранным ID. В моём запуске до и после замены контейнеров сохранилась такая запись:

```json
{"time": 1796566329.7135096, "protocol": "grpc", "max_new_tokens": 24, "caption": "In this image we can see two cats on the couch.", "model_version": "smolvlm-256m-7e3e67edbbed-caption-v1", "request_id": "35c3f032ddb840ecb6e52e3683588313", "image_sha256": "03e3947df1ec190bbcc1f3cf47e56a5b60f9415be1ba072d1837d49380538b5c"}
```

Подтверждения: [журнал до удаления](starter/evidence/log-before.txt) и [журнал после замены](starter/evidence/log-after.txt). При повторении проверки ID будет другим. Новые журналы сохраняются в `state/verification/`, чтобы не перезаписывать приложенные результаты.

После проверки освободите имя контейнера. Именованный том при этом сохраняется:

```bash
docker rm -f hw2-http
```

### 3.4. Запуск без весов
Проверим, что произойдет при запуске без весов

Создайте пустой каталог и подключите его вместо каталога модели. В Git Bash путь переводится в Windows-формат; в Linux/macOS используется исходный путь:

```bash
empty_dir=$(mktemp -d)
empty_mount="$empty_dir"
if command -v cygpath >/dev/null 2>&1; then
  empty_mount=$(cygpath -m "$empty_dir")
fi

docker run --rm \
  --mount "type=bind,source=$empty_mount,target=/models,readonly" \
  hw2:model http
echo "exit code: $?"
```

Как и ожидалось, без весов сервис не запустился. В терминале получим:

```text
FileNotFoundError: Model files missing in /models
ERROR:    Application startup failed. Exiting.
exit code: 3
```

Полный вывод приложен в [model-missing.txt](starter/evidence/model-missing.txt).

## Сохранённые результаты

В [starter/evidence/](starter/evidence/) собраны вывод pytest, вывод клиента, обе ожидаемые ошибки и журналы до и после замены контейнеров. Файлы `pytest.txt`, `check.txt` и `log-before.txt` перенесены из сохранённой истории терминала; остальные результаты сохранены во время проверок. Это результаты описанного выше запуска, при оформлении README проверки повторно не запускались.
