## Вывод pytest
```
fabulon@avtobus:~/repose/mlops_hw2/starter$ bash run_tools.sh pytest -q

Resolved 50 packages in 10ms
Audited 47 packages in 11ms
............................                                             [100%]
=============================== warnings summary ===============================
../../venv/lib/python3.13/site-packages/fastapi/testclient.py:1
  /venv/lib/python3.13/site-packages/fastapi/testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
    from starlette.testclient import TestClient as TestClient  # noqa

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
28 passed, 1 warning in 10.08s
```

## Ответы модели
```bash
fabulon@avtobus:~/repose/mlops_hw2/starter$ bash run_tools.sh python check.py \
  --http http://hw2-http:8000 \
  --grpc hw2-grpc:50051 \
  --report state/responses.json
Resolved 50 packages in 0.85ms
Audited 47 packages in 0.61ms
cats-default: In this image we can see two cats on the couch.
bee-24: In this image there are flowers and plants.
candy-24: In this image we can see a hand with some objects on it.
cats-one-token: In
OK: 4 captions × Python/HTTP/gRPC; 6 shared invalid inputs + invalid HTTP base64
```

## Права на модель
```bash
fabulon@avtobus:~/repose/mlops_hw2/starter$ docker exec hw2-http python -c \
  'from pathlib import Path; Path("/models/write-probe").write_text("x")'
Traceback (most recent call last):
  File "<string>", line 1, in <module>
    from pathlib import Path; Path("/models/write-probe").write_text("x")
                              ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^
  File "/usr/local/lib/python3.13/pathlib/_local.py", line 555, in write_text
    return PathBase.write_text(self, data, encoding, errors, newline)
           ~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.13/pathlib/_abc.py", line 651, in write_text
    with self.open(mode='w', encoding=encoding, errors=errors, newline=newline) as f:
         ~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.13/pathlib/_local.py", line 537, in open
    return io.open(self, mode, buffering, encoding, errors, newline)
           ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
OSError: [Errno 30] Read-only file system: '/models/write-probe'
```

## Общий журнал
```
d4252dfa0a2b432884eb53e886341a95
```
```
{"time": 1796680295.5231326, "protocol": "grpc", "max_new_tokens": 24, "caption": "In this image we can see two cats on the couch.", "model_version": "smolvlm-256m-7e3e67edbbed-caption-v1", "request_id": "d4252dfa0a2b432884eb53e886341a95", "image_sha256": "03e3947df1ec190bbcc1f3cf47e56a5b60f9415be1ba072d1837d49380538b5c"}
```

## Сохранность журнала

```
fabulon@avtobus:~/repose/mlops_hw2/starter$ docker rm -f hw2-http hw2-grpc
hw2-http
hw2-grpc
fabulon@avtobus:~/repose/mlops_hw2/starter$ docker run -d --name hw2-http --network hw2-network \
  -p 127.0.0.1:8000:8000 \
  --mount type=bind,source="$PWD/../assets",target=/models,readonly \
  --mount type=volume,source=hw2-logs,target=/logs \
  hw2:model http
b86dd99b807a57b128dc6d4191dff214d83e44767ebba6e01ffb9f033ab60260
fabulon@avtobus:~/repose/mlops_hw2/starter$ docker exec hw2-http cat /logs/requests.jsonl
{"time": 1796680292.9581437, "protocol": "http", "max_new_tokens": 24, "caption": "In this image we can see two cats on the couch.", "model_version": "smolvlm-256m-7e3e67edbbed-caption-v1", "request_id": "5a006a865aba46e3a1c6c51c33da2b8b", "image_sha256": "03e3947df1ec190bbcc1f3cf47e56a5b60f9415be1ba072d1837d49380538b5c"}
{"time": 1796680295.5231326, "protocol": "grpc", "max_new_tokens": 24, "caption": "In this image we can see two cats on the couch.", "model_version": "smolvlm-256m-7e3e67edbbed-caption-v1", "request_id": "d4252dfa0a2b432884eb53e886341a95", "image_sha256": "03e3947df1ec190bbcc1f3cf47e56a5b60f9415be1ba072d1837d49380538b5c"}
{"time": 1796680300.5510828, "protocol": "http", "max_new_tokens": 24, "caption": "In this image there are flowers and plants.", "model_version": "smolvlm-256m-7e3e67edbbed-caption-v1", "request_id": "26811f456e0b4f2886e7d8953d2ae6dc", "image_sha256": "819c4825b32253c13b84d8105c0b7ea689b5efe837f354fa212844199c0c83bc"}
{"time": 1796680302.9329019, "protocol": "grpc", "max_new_tokens": 24, "caption": "In this image there are flowers and plants.", "model_version": "smolvlm-256m-7e3e67edbbed-caption-v1", "request_id": "26d1b58821514a388bc1d5dd410c6144", "image_sha256": "819c4825b32253c13b84d8105c0b7ea689b5efe837f354fa212844199c0c83bc"}
{"time": 1796680308.2572665, "protocol": "http", "max_new_tokens": 24, "caption": "In this image we can see a hand with some objects on it.", "model_version": "smolvlm-256m-7e3e67edbbed-caption-v1", "request_id": "9e7aa82a5ba4403083f8a4cf624301dd", "image_sha256": "99cc4f5acf82f5f8a00654abae4aad3cb1d8df173954df612fdbf354869042aa"}
{"time": 1796680310.9148865, "protocol": "grpc", "max_new_tokens": 24, "caption": "In this image we can see a hand with some objects on it.", "model_version": "smolvlm-256m-7e3e67edbbed-caption-v1", "request_id": "0e178a4d32ab4abba66827f85fd180be", "image_sha256": "99cc4f5acf82f5f8a00654abae4aad3cb1d8df173954df612fdbf354869042aa"}
{"time": 1796680314.942733, "protocol": "http", "max_new_tokens": 1, "caption": "In", "model_version": "smolvlm-256m-7e3e67edbbed-caption-v1", "request_id": "4f8e91f09a4941cf97b3623d75025edd", "image_sha256": "03e3947df1ec190bbcc1f3cf47e56a5b60f9415be1ba072d1837d49380538b5c"}
{"time": 1796680317.036628, "protocol": "grpc", "max_new_tokens": 1, "caption": "In", "model_version": "smolvlm-256m-7e3e67edbbed-caption-v1", "request_id": "bbd7f170be3f4b738b7fd3592e5a5c7f", "image_sha256": "03e3947df1ec190bbcc1f3cf47e56a5b60f9415be1ba072d1837d49380538b5c"}
```

## Запуск без весов
```
fabulon@avtobus:~/repose/mlops_hw2/starter$ empty_dir=$(mktemp -d)
docker run --rm \
  --mount type=bind,source="$empty_dir",target=/models,readonly \
  hw2:model http
INFO:     Started server process [1]
INFO:     Waiting for application startup.
ERROR:    Traceback (most recent call last):
  File "/usr/local/lib/python3.13/site-packages/starlette/routing.py", line 654, in lifespan
    async with self.lifespan_context(app) as maybe_state:
               ~~~~~~~~~~~~~~~~~~~~~^^^^^
  File "/usr/local/lib/python3.13/contextlib.py", line 214, in __aenter__
    return await anext(self.gen)
           ^^^^^^^^^^^^^^^^^^^^^
  File "/app/service.py", line 29, in lifespan
    app.state.runner = ModelRunner()
                       ~~~~~~~~~~~^^
  File "/app/model.py", line 73, in __init__
    manifest = verify_model(model_dir)
  File "/app/model.py", line 55, in verify_model
    raise FileNotFoundError(f"Model files missing in {model_dir}")
FileNotFoundError: Model files missing in /models

ERROR:    Application startup failed. Exiting.
```