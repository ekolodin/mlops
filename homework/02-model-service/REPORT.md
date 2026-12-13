# ДЗ-2: HTTP и gRPC

Модель — SmolVLM-256M-Instruct. Ревизия и хеши файлов: `assets/manifest.json`.

## Запуск и проверка

Команды выполняются из `homework/02-model-service/starter` в Linux/WSL с Docker.

```bash
docker build -t hw2:model .
docker network inspect hw2-network >/dev/null 2>&1 || docker network create hw2-network
docker volume create hw2-logs

docker run --rm --entrypoint python \
  -e HF_HUB_OFFLINE=0 -e TRANSFORMERS_OFFLINE=0 -e HF_HUB_DISABLE_XET=1 \
  -v "$PWD/..:/homework" -w /homework/starter hw2:model download_model.py
docker run --rm --entrypoint sh -e MODEL_DIR=/homework/assets \
  -v "$PWD/..:/homework" -w /homework/starter hw2:model -c \
  'python -m grpc_tools.protoc -Iproto --python_out=. --grpc_python_out=. proto/predict.proto && pip install pytest==9.1.1 && python -m pytest -q'

docker run -d --name hw2-http --network hw2-network -p 127.0.0.1:8000:8000 \
  --mount type=bind,source="$PWD/../assets",target=/models,readonly \
  --mount type=volume,source=hw2-logs,target=/logs hw2:model http
docker run -d --name hw2-grpc --network hw2-network -p 127.0.0.1:50051:50051 \
  --mount type=bind,source="$PWD/../assets",target=/models,readonly \
  --mount type=volume,source=hw2-logs,target=/logs hw2:model grpc

curl http://127.0.0.1:8000/health
docker logs hw2-grpc
docker run --rm --network hw2-network --entrypoint python \
  -e MODEL_DIR=/homework/assets -v "$PWD/..:/homework" -w /homework/starter \
  hw2:model check.py --http http://hw2-http:8000 --grpc hw2-grpc:50051 \
  --report state/responses.json
```

Дождитесь готовности обоих сервисов перед запуском клиента.

Проверка прав и журнала:

```bash
docker exec hw2-http python -c 'from pathlib import Path; Path("/models/write-probe").write_text("x")'
docker exec hw2-http cat /logs/requests.jsonl
docker rm -f hw2-http hw2-grpc
docker run -d --name hw2-http --network hw2-network -p 127.0.0.1:8000:8000 \
  --mount type=bind,source="$PWD/../assets",target=/models,readonly \
  --mount type=volume,source=hw2-logs,target=/logs hw2:model http
docker exec hw2-http cat /logs/requests.jsonl

empty_dir=$(mktemp -d)
docker run --rm --mount type=bind,source="$empty_dir",target=/models,readonly hw2:model http
```

## Результаты

- `pytest`: **28 passed, 1 warning**.
- Клиент: `OK: 4 captions × Python/HTTP/gRPC; 6 shared invalid inputs + invalid HTTP base64`.
- Запись в каталог весов: `OSError: [Errno 30] Read-only file system`.
- Запуск без весов: `FileNotFoundError: Model files missing in /models`.
- До и после пересоздания контейнеров в журнале присутствовала одна и та же gRPC-запись:

```json
{"time":1796751090.3534296,"protocol":"grpc","max_new_tokens":24,"caption":"In this image we can see two cats on the couch.","model_version":"smolvlm-256m-7e3e67edbbed-caption-v1","request_id":"294332f5d836456f85e44541925bc4c0","image_sha256":"03e3947df1ec190bbcc1f3cf47e56a5b60f9415be1ba072d1837d49380538b5c"}
```

Дополнительные тесты: PNG на границе 1024×1024 проверяет включение предельного размера; GIF проверяет отклонение неподдерживаемого формата.
