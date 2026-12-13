# HW-02
## Подготовка и тесты

Нужны Bash, Docker с доступом к демону, `curl` и доступ в интернет для первой сборки и загрузки весов. Из корня репозитория выполните:

```bash
cd homework/02-model-service/starter
bash run_tools.sh python download_model.py
bash run_tools.sh python -m grpc_tools.protoc -Iproto \
  --python_out=. --grpc_python_out=. proto/predict.proto
bash run_tools.sh pytest -q
```

`download_model.py` сохраняет модель в `../assets/model` и сверяет SHA-256 с манифестом. `run_tools.sh` создаёт сеть `hw2-network`. Все следующие команды выполняются из того же каталога `starter/`.

Результат pytest:

```text
............................                                             [100%]
28 passed, 1 warning in 12.27s
```

Starlette предупредил об устаревшем использовании `httpx` в `TestClient`.

В собственных тестах проверены два случая:

- PNG размером `1024 × 1024` принимается. Тест ловит ошибку на границе, если отклоняется изображение ровно на лимите пикселей.
- Корректный GIF отклоняется. Тест ловит отсутствие проверки формата у файла, который Pillow умеет открывать.

## Запуск HTTP и gRPC

Оба сервиса запускаются из образа `hw2:model`. Каталог с весами и манифестом подключается с хоста в `/models` только для чтения. Именованный том `hw2-logs` хранит общий журнал в `/logs/requests.jsonl` и сохраняет его между запусками контейнеров.

```bash
docker build -t hw2:model .
docker volume create hw2-logs
assets_dir="$(cd ../assets && pwd)"

start_http() {
  docker run -d --name hw2-http --network hw2-network -p 127.0.0.1:8000:8000 \
    --mount "type=bind,source=$assets_dir,target=/models,readonly" \
    --mount type=volume,source=hw2-logs,target=/logs hw2:model http
}

start_http
docker run -d --name hw2-grpc --network hw2-network -p 127.0.0.1:50051:50051 \
  --mount "type=bind,source=$assets_dir,target=/models,readonly" \
  --mount type=volume,source=hw2-logs,target=/logs hw2:model grpc
```

После загрузки модели проверьте готовность. Функция `start_http` понадобится ещё раз при проверке журнала, поэтому используйте ту же оболочку.

```bash
curl -fsS --retry 30 --retry-connrefused --retry-delay 2 http://127.0.0.1:8000/health
docker logs hw2-grpc
```

```text
{"ready":true,"model_version":"smolvlm-256m-7e3e67edbbed-caption-v1"}
gRPC ready model_version=smolvlm-256m-7e3e67edbbed-caption-v1
```

## Приёмочная проверка

```bash
bash run_tools.sh python check.py \
  --http http://hw2-http:8000 --grpc hw2-grpc:50051 --report state/responses.json
```

Клиент сверяет подписи, версии модели и хеши изображений с прямым вызовом из Python. Он проверяет уникальность всех восьми сетевых ID и коды ошибок на неверных запросах.

```text
cats-default: In this image we can see two cats on the couch.
bee-24: In this image there are flowers and plants.
candy-24: In this image we can see a hand with some objects on it.
cats-one-token: In
OK: 4 captions × Python/HTTP/gRPC; 6 shared invalid inputs + invalid HTTP base64
```

### Каталог модели доступен только для чтения

Команда ожидаемо завершается с ошибкой:

```bash
docker exec hw2-http python -c \
  'from pathlib import Path; Path("/models/write-probe").write_text("x")'
```

```text
OSError: [Errno 30] Read-only file system: '/models/write-probe'
```

### Общий журнал сохраняется после замены контейнеров

Возьмите ID первого gRPC-ответа из отчёта клиента. Считайте запись через HTTP-контейнер, удалите оба контейнера и повторите чтение из нового HTTP-контейнера с тем же томом.

```bash
request_id="$(bash run_tools.sh python -c 'import json; from pathlib import Path; rows = json.loads(Path("state/responses.json").read_text()); print(next(row["request_id"] for row in rows if row["protocol"] == "grpc"))')"
before="$(docker exec hw2-http cat /logs/requests.jsonl | grep -F "$request_id")"
docker rm -f hw2-http hw2-grpc
start_http
curl -fsS --retry 30 --retry-connrefused --retry-delay 2 http://127.0.0.1:8000/health
after="$(docker exec hw2-http cat /logs/requests.jsonl | grep -F "$request_id")"
printf 'До замены: %s\nПосле замены: %s\n' "$before" "$after"
test -n "$before" && test "$before" = "$after"
docker rm -f hw2-http
```

При проверке обе строки совпали побайтно:

```text
До замены: {"time": 1797173625.8497024, "protocol": "grpc", "max_new_tokens": 24, "caption": "In this image we can see two cats on the couch.", "model_version": "smolvlm-256m-7e3e67edbbed-caption-v1", "request_id": "14d44734ea554bb2b3c3463d3c8938f7", "image_sha256": "03e3947df1ec190bbcc1f3cf47e56a5b60f9415be1ba072d1837d49380538b5c"}
После замены: {"time": 1797173625.8497024, "protocol": "grpc", "max_new_tokens": 24, "caption": "In this image we can see two cats on the couch.", "model_version": "smolvlm-256m-7e3e67edbbed-caption-v1", "request_id": "14d44734ea554bb2b3c3463d3c8938f7", "image_sha256": "03e3947df1ec190bbcc1f3cf47e56a5b60f9415be1ba072d1837d49380538b5c"}
```

### Запуск с пустым каталогом весов

```bash
empty_dir="$(mktemp -d)"
docker run --rm --mount "type=bind,source=$empty_dir,target=/models,readonly" hw2:model http
```

```text
FileNotFoundError: Model files missing in /models
```