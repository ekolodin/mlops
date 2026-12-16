# ДЗ-2. Одна модель, два интерфейса: Docker и gRPC

## Структура (ветка `hw02`)

- `assets/` — изображения и метаданные (`images/`, `cases.json`, `manifest.json`); веса в Git не входят.
- `starter/` — сервис, proto, Dockerfile, тесты, скрипт запуска.

## Запуск и проверка (WSL2 Ubuntu)

```bash
cd starter
sed -i 's/\r$//' run_tools.sh

bash run_tools.sh python download_model.py
bash run_tools.sh pytest -q tests/test_given.py

bash run_tools.sh python -m grpc_tools.protoc -Iproto \
  --python_out=. --grpc_python_out=. proto/predict.proto
bash run_tools.sh pytest -q

docker build -t hw2:model .
docker network create hw2-network 2>/dev/null || true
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

bash run_tools.sh python check.py \
  --http http://hw2-http:8000 \
  --grpc hw2-grpc:50051 \
  --report state/responses.json