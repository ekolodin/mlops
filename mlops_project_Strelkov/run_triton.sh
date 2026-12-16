#!/bin/sh
set -eu

# В пакете NVIDIA есть готовый сервер и отдельный Python backend для каждой версии Python.
export PATH="$PWD/.venv/bin:$PATH"
triton="$PWD/.venv/lib/python3.12/site-packages/pytriton/tritonserver"
ln -sf "$triton/python_backend_stubs/3.12/triton_python_backend_stub" "$triton/backends/python/"

exec "$triton/bin/tritonserver" --model-repository="$PWD/models" \
    --backend-directory="$triton/backends" --http-address=127.0.0.1 \
    --allow-grpc=false --allow-metrics=false
