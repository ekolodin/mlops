# ДЗ 2

На вход фотка, на выход подпись от SmolVLM. В HTTP фотка base64, в gRPC байтами. Образ один, веса только читать, лог общий.

```bash
cd starter
bash run_tools.sh python download_model.py
bash run_tools.sh pytest -q tests/test_given.py
bash run_tools.sh python -m grpc_tools.protoc -Iproto --python_out=. --grpc_python_out=. proto/predict.proto
bash run_tools.sh pytest -q

docker build -t hw2:model .
docker volume create hw2-logs
assets="$(cd ../assets && pwd)"

run_service() {
  docker run -d --name "hw2-$1" --network hw2-network -p "127.0.0.1:$2:$2" \
    --mount "type=bind,source=$assets,target=/models,readonly" \
    --mount type=volume,source=hw2-logs,target=/logs hw2:model "$1"
}

run_service http 8000
run_service grpc 50051
```

Когда оба поднялись

```bash
curl -fsS http://127.0.0.1:8000/health
docker logs hw2-grpc
bash run_tools.sh python check.py --http http://hw2-http:8000 --grpc hw2-grpc:50051 --report state/responses.json
```

```bash
docker exec hw2-http python -c 'from pathlib import Path; Path("/models/write-probe").write_text("x")'

before=$(docker exec hw2-http cat /logs/requests.jsonl)
docker rm -f hw2-http hw2-grpc
run_service http 8000
after=$(docker exec hw2-http cat /logs/requests.jsonl)
docker rm -f hw2-http
test -n "$before" && test "$before" = "$after"

empty_dir=$(mktemp -d)
docker run --rm --mount "type=bind,source=$empty_dir,target=/models,readonly" hw2:model http
rmdir "$empty_dir"
```

Два теста добавил на PNG ровно на лимите пикселей и на битую CRC. На битой CRC ждём 422. [Вывод прогона](check.txt).

При подготовке использовался ИИ. Все команды запуска, тесты и проверки из этого README выполнены, результаты приведены в check.txt.
