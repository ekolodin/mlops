#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if ! command -v docker >/dev/null 2>&1; then
  echo 'Docker is required. In WSL, enable Docker Desktop WSL integration.' >&2
  exit 1
fi
docker info >/dev/null
test -f model_repository/text_encoder/1/model.onnx
test -f model_repository/text_preprocess/1/tokenizer/tokenizer.json
mkdir -p report
docker compose up -d --build --wait --wait-timeout 300 triton
trap 'docker compose logs --no-color triton > report/triton.log 2>&1' EXIT
curl --fail --silent --show-error http://localhost:8000/v2/models/ensemble/ready
printf 'HTTP 200: /v2/models/ensemble/ready\n' > report/ready.txt
.venv/bin/python sanity_check.py --warmup 20 2>&1 | tee report/sanity_check.log
.venv/bin/python capture_environment.py --output report/benchmark_environment.json
docker version --format '{{.Server.Version}}' > report/docker-version.txt
docker compose version >> report/docker-version.txt
docker compose images --format json > report/docker-images.json
docker compose exec -T triton python3 -m pip freeze > report/server-requirements.lock.txt
docker compose run --rm perf --version > report/perf-version.txt 2>&1
docker compose run --rm perf \
  -m ensemble -i http -u triton:8000 -b 1 \
  --input-data inputs.json --concurrency-range 1:4:3 --percentile=95 \
  --measurement-mode time_windows --measurement-interval 5000 \
  --stability-percentage 10 --max-trials 20 \
  -f report/results.csv 2>&1 | tee report/perf.log
.venv/bin/python summarize_results.py
.venv/bin/python render_report.py
echo 'Measured results saved in report/results.csv and report/README.md'
