#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python=${PYTHON_BIN:-"$PWD/.venv/bin/python"}
build_image=mlops-hw03-buildbase:2.75.0
cpu_image=mlops-hw03-cpu:2.75.0

if ! docker image inspect "$build_image" "$cpu_image" >/dev/null 2>&1; then
    build_root=$(mktemp -d /tmp/mlops-hw03-build.XXXXXX)
    builder=""
    cleanup() {
        if [[ -n "$builder" ]]; then
            docker rm "$builder" >/dev/null 2>&1 || true
        fi
        rm -rf "$build_root"
    }
    trap cleanup EXIT

    git clone --depth 1 --branch v2.75.0 \
        https://github.com/triton-inference-server/server.git "$build_root/server"
    (
        cd "$build_root/server"
        "$python" build.py --dryrun --target-platform=linux --target-machine=aarch64 \
            --backend=python --backend=ensemble --endpoint=http \
            --enable-logging --enable-stats --build-parallel=2 --no-container-interactive
    )
    source_dir="$build_root/server"
    docker build -t "$build_image" -f "$source_dir/build/Dockerfile.buildbase" "$source_dir"
    builder=$(docker create -w /workspace/build -e TRITON_RELEASE_VERSION=2.75.0 "$build_image" ./cmake_build)
    docker start -a "$builder"
    test "$(docker inspect -f '{{.State.ExitCode}}' "$builder")" -eq 0
    docker cp "$builder:/tmp/tritonbuild/install" "$source_dir/build/"
    docker build -t "$cpu_image" -f "$source_dir/build/Dockerfile" "$source_dir"
fi

docker build --pull=false -t mlops-hw03-triton:2.75.0 .
