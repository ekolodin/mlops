#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

container=${TRITON_CONTAINER:-mlops-hw03}
python=${PYTHON_BIN:-"$PWD/.venv/bin/python"}
sdk="$PWD/.artifacts/sdk"
archive="tritonserver_sdk-2.75.0%2Bnv26.11-cu135-cp312-manylinux_2_28-aarch64.zip"
binary=tritonserver_sdk/install/bin/perf_analyzer

if [[ ! -x "$sdk/$binary" ]]; then
    mkdir -p "$sdk"
    curl -fsSL --retry 3 "https://github.com/triton-inference-server/server/releases/download/v2.75.0/$archive" -o "$sdk/sdk.zip"
    (cd "$sdk" && echo '7a061f08f4f36c037327d438827a08d07931b24133e7b4424a81817f1e21586b  sdk.zip' | shasum -a 256 -c -)
    unzip -oq "$sdk/sdk.zip" "$binary" 'tritonserver_sdk/install/lib64/*.so' -d "$sdk"
    chmod +x "$sdk/$binary"
fi

"$python" - <<'PY'
import json
from pathlib import Path

from client import infer

text = json.loads(Path("inputs.json").read_text())["data"][0]["TEXT"][0]
for _ in range(10):
    infer([text])
PY

mkdir -p report
docker run --rm --pull=never --network "container:$container" \
    --mount "type=bind,src=$sdk,dst=/sdk,readonly" \
    --mount "type=bind,src=$PWD/inputs.json,dst=/data/inputs.json,readonly" \
    --mount "type=bind,src=$PWD/report,dst=/report" \
    -e LD_LIBRARY_PATH=/sdk/tritonserver_sdk/install/lib64:/opt/tritonserver/lib \
    --entrypoint "/sdk/$binary" mlops-hw03-triton:2.75.0 \
    -m ensemble -i http -u localhost:8000 -b 1 --input-data /data/inputs.json \
    --concurrency-range 1:4:3 --percentile=95 --measurement-interval=3000 \
    -f /report/results.csv
