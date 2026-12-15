#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/starter"

if ! docker network inspect hw2-network >/dev/null 2>&1; then
  docker network create hw2-network >/dev/null
fi

docker rm -f hw2-http hw2-grpc >/dev/null 2>&1 || true
docker volume rm hw2-logs >/dev/null 2>&1 || true
docker volume create hw2-logs >/dev/null

run_http() {
  docker run -d --name hw2-http --network hw2-network -p 127.0.0.1:8000:8000 \
    --mount type=bind,source="$PWD/../assets",target=/models,readonly \
    --mount type=volume,source=hw2-logs,target=/logs \
    hw2:model http
}

wait_http() {
  for _ in $(seq 1 60); do
    if curl -sf http://127.0.0.1:8000/health >/dev/null; then
      return 0
    fi
    sleep 2
  done
  echo "HTTP did not become ready" >&2
  docker logs hw2-http >&2 || true
  exit 1
}

wait_grpc() {
  for _ in $(seq 1 30); do
    if docker logs hw2-grpc 2>&1 | grep -q "gRPC ready"; then
      return 0
    fi
    sleep 2
  done
  echo "gRPC did not become ready" >&2
  docker logs hw2-grpc >&2 || true
  exit 1
}

run_http
docker run -d --name hw2-grpc --network hw2-network -p 127.0.0.1:50051:50051 \
  --mount type=bind,source="$PWD/../assets",target=/models,readonly \
  --mount type=volume,source=hw2-logs,target=/logs \
  hw2:model grpc
wait_http
health=$(curl -sf http://127.0.0.1:8000/health)
printf '%s\n' "$health"
printf '%s\n' "$health" | grep -q '"ready":true\|"ready": true'
wait_grpc
docker logs hw2-grpc

bash run_tools.sh python check.py \
  --http http://hw2-http:8000 --grpc hw2-grpc:50051 --report state/responses.json

python3 - <<'PY'
import base64, json, sys, urllib.error, urllib.request
from io import BytesIO
from PIL import Image

out = BytesIO()
Image.new("RGB", (16, 16)).save(out, format="PNG")
data = bytearray(out.getvalue())
index = data.index(b"IDAT")
length = int.from_bytes(data[index - 4 : index], "big")
data[index + 4 + length] ^= 0xFF


def post(body):
    request = urllib.request.Request(
        "http://127.0.0.1:8000/predict",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        return urllib.request.urlopen(request).status
    except urllib.error.HTTPError as error:
        return error.code


checks = {
    "HTTP broken CRC PNG": post({"image_base64": base64.b64encode(bytes(data)).decode()}),
    "HTTP non-ASCII base64": post({"image_base64": "я"}),
}
for name, code in checks.items():
    print(f"{name} -> {code}")
failed = [name for name, code in checks.items() if code != 422]
if failed:
    sys.exit(f"expected HTTP 422, got failures: {failed}")
PY

bash run_tools.sh python - <<'PY'
import sys
from io import BytesIO

import grpc
import predict_pb2
import predict_pb2_grpc
from PIL import Image

out = BytesIO()
Image.new("RGB", (16, 16)).save(out, format="PNG")
data = bytearray(out.getvalue())
index = data.index(b"IDAT")
length = int.from_bytes(data[index - 4 : index], "big")
data[index + 4 + length] ^= 0xFF
stub = predict_pb2_grpc.PredictorStub(grpc.insecure_channel("hw2-grpc:50051"))
try:
    stub.Predict(predict_pb2.CaptionRequest(image=bytes(data)), timeout=10)
except grpc.RpcError as error:
    print("gRPC broken CRC PNG ->", error.code())
    if error.code() != grpc.StatusCode.INVALID_ARGUMENT:
        sys.exit(f"expected INVALID_ARGUMENT, got {error.code()}")
else:
    sys.exit("gRPC accepted a broken PNG")
PY

echo "--- read-only probe"
if output=$(docker exec hw2-http python -c 'from pathlib import Path; Path("/models/write-probe").write_text("x")' 2>&1); then
  echo "write to /models succeeded" >&2
  exit 1
fi
printf '%s\n' "$output" | tail -2
printf '%s\n' "$output" | grep -q "Read-only file system"

echo "--- shared log"
RID=$(python3 -c 'import json
def walk(value):
    if isinstance(value, dict):
        if value.get("protocol") == "grpc" and "request_id" in value:
            yield value["request_id"]
        for item in value.values():
            yield from walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from walk(item)
print(next(walk(json.load(open("state/responses.json")))))')
echo "grpc request_id=$RID"
docker exec hw2-http cat /logs/requests.jsonl | grep -F "$RID"

echo "--- replace containers"
docker rm -f hw2-http hw2-grpc
run_http
wait_http
docker exec hw2-http cat /logs/requests.jsonl | grep -F "$RID"
docker rm -f hw2-http

echo "--- no weights"
empty_dir=$(mktemp -d)
set +e
missing=$(docker run --rm --mount type=bind,source="$empty_dir",target=/models,readonly hw2:model http 2>&1)
status=$?
set -e
printf '%s\n' "$missing" | tail -3
if [[ "$status" -eq 0 ]] || ! printf '%s\n' "$missing" | grep -q "Model files missing"; then
  echo "expected startup to fail with Model files missing" >&2
  exit 1
fi
