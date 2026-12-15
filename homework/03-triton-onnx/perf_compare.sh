#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p report/perf_runs
start() {
  sed -i "s/instance_group \[{ kind: KIND_CPU count: [0-9]* }\]/instance_group [{ kind: KIND_CPU count: $1 }]/" model_repository/preprocess/config.pbtxt
  docker rm -f hw3-triton >/dev/null 2>&1 || true
  docker run -d --name hw3-triton --network hw3-network --shm-size=1g -p 127.0.0.1:8000:8000 -v "$PWD/model_repository:/models:ro" hw3-triton tritonserver --model-repository=/models --disable-auto-complete-config >/dev/null
  ready=0
  for _ in $(seq 1 60); do
    if curl -sf -o /dev/null localhost:8000/v2/models/ensemble/ready; then
      ready=1
      break
    fi
    sleep 3
  done
  if [[ "$ready" -ne 1 ]]; then
    echo "ensemble is not ready" >&2
    docker logs hw3-triton >&2 || true
    exit 1
  fi
  for _ in 1 2 3 4 5; do
    .venv/bin/python sanity_check.py >/dev/null
  done
}
perf() {
  docker run --rm --network hw3-network -v $PWD:/work -w /work -u 1000:1000 nvcr.io/nvidia/tritonserver:25.08-py3-sdk perf_analyzer -m ensemble -i http -u hw3-triton:8000 -b 1 --input-data inputs/inputs.json --concurrency-range 1:4:3 --percentile=95 --measurement-interval 10000 --stability-percentage 20 -f report/perf_runs/count$1_run$2.csv > report/perf_runs/count$1_run$2.txt 2>&1
}
for c in 1 2; do
  start $c
  for run in 1 2 3; do perf $c $run; done
done
echo done
