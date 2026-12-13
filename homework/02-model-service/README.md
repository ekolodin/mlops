# Запуск

Для запуска нужны Bash и Docker. На Windows откройте Git Bash или WSL с доступом к Docker, на macOS и Linux - Bash. Откройте каталог `02-model-service`, в котором лежит этот README, и выполните блок ниже. Если вы уже в `starter/`, блок можно выполнить в том же терминале.

```bash
if [[ -f starter/run_tools.sh ]]; then cd starter; fi
case "$(uname -s)" in
MINGW*|MSYS*)  # Git Bash на Windows
export MSYS_NO_PATHCONV=1
assets_dir=$(cygpath -am ../assets)
tools_script=run_tools_win.sh
;;
*)             # macOS, Linux и WSL
assets_dir=$(cd ../assets && pwd -P)
tools_script=run_tools.sh
;;
esac
# manifest.json входит в репозиторий и доступен ещё до загрузки весов.
if [[ ! -f "$tools_script" || ! -f "$assets_dir/manifest.json" ]]; then
unset assets_dir tools_script
echo 'Откройте каталог 02-model-service и повторите этот блок.' >&2
fi
```

## 1. Проверка готовности сервиса

```bash
docker ps --filter name=hw2-
curl -fsS http://127.0.0.1:8000/health
```

Если в списке присутствуют `hw2-http` и `hw2-grpc`, а `/health` возвращает `"ready":true`, перейдите к шагу 3.

### 2. Запуск сервиса

Если контейнеры просто остановлены:
```bash
docker start hw2-http hw2-grpc
```

Для полного запуска:
```bash
bash "$tools_script" python download_model.py
bash "$tools_script" python -m grpc_tools.protoc -Iproto \
--python_out=. --grpc_python_out=. proto/predict.proto

docker build -t hw2:model .
docker volume create hw2-logs

docker run -d --name hw2-http --network hw2-network \
-p 127.0.0.1:8000:8000 \
--mount "type=bind,source=${assets_dir:?Сначала выполните блок подготовки},target=/models,readonly" \
--mount type=volume,source=hw2-logs,target=/logs \
hw2:model http

docker run -d --name hw2-grpc --network hw2-network \
-p 127.0.0.1:50051:50051 \
--mount "type=bind,source=${assets_dir:?Сначала выполните блок подготовки},target=/models,readonly" \
--mount type=volume,source=hw2-logs,target=/logs \
hw2:model grpc
```
Подождав запуска проверить:

```bash
curl -fsS http://127.0.0.1:8000/health
docker logs --tail 5 hw2-grpc
```
Продолжить, когда все будут `ready`

### 3. Отправка фото
```bash
{
    printf '{"image_base64":"'
    base64 < ../assets/images/cats.jpg | tr -d '\r\n'
    printf '"}'
} | curl -fsS http://127.0.0.1:8000/predict \
        -H 'Content-Type: application/json' \
        --data-binary @-
```

### 4. Проверка HTTP и gRPC

```bash
bash "$tools_script" python check.py \
    --http http://hw2-http:8000 \
    --grpc hw2-grpc:50051 \
    --report state/responses.json
```

Признак успеха:

> OK: 4 captions × Python/HTTP/gRPC; 6 shared invalid inputs + invalid HTTP base64

После проверки `docker stop hw2-http hw2-grpc`.

### 5. Проверка хранения весов и журнала

1. Проверить, что каталог весов доступен только для чтения.

    ```bash
    docker exec hw2-http python -c \
        'from pathlib import Path; Path("/models/write-probe").write_text("x")'
    ```

    Ожидаемая ошибка - OSError: [Errno 30] Read-only file system. Она подтверждает, что запись блокирует файловая система.

    ```text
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

2. Найти в HTTP-контейнере запись о запросе, который обработал gRPC.      Взять request_id из отчёта, созданного нашим запуском check.py:

    ```bash
    request_id=$(docker exec -i hw2-http python -c \
    'import json, sys; print(next(r["request_id"] for r in json.load(sys.stdin) if r["protocol"] == "grpc"))' \
    < state/responses.json)

    log_entry() {
    test -n "$request_id" &&
        MSYS_NO_PATHCONV=1 docker exec hw2-http cat /logs/requests.jsonl |
        grep -F -- "$request_id"
    }

    log_entry > state/grpc-before.jsonl && cat state/grpc-before.jsonl
    ```

    Перед следующим шагом убедиться, что команда вывела строку с "protocol": "grpc" и нашим request_id.

    ```text
    {"time": 1797172908.368749, "protocol": "grpc", "max_new_tokens": 24, "caption": "In this image we can see two cats on the couch.", "model_version": "smolvlm-256m-7e3e67edbbed-caption-v1", "request_id": "c67e84b91b0d4d908c57c4c40440acda", "image_sha256": "03e3947df1ec190bbcc1f3cf47e56a5b60f9415be1ba072d1837d49380538b5c"}
    ```

3. Заменить контейнеры и сравнить запись. Удалить оба контейнера, затем запустите новый HTTP-контейнер с тем же томом hw2-logs:

    ```bash
    docker rm -f hw2-http hw2-grpc

    docker run -d --name hw2-http --network hw2-network \
        -p 127.0.0.1:8000:8000 \
        --mount "type=bind,source=${assets_dir:?Сначала выполните блок подготовки},target=/models,readonly" \
        --mount type=volume,source=hw2-logs,target=/logs \
        hw2:model http
    
    log_entry > state/grpc-after.jsonl &&
        diff -u state/grpc-before.jsonl state/grpc-after.jsonl &&
        echo "Запись gRPC сохранилась без изменений"
    ```

    Если появилось подтверждение, обе копии записи совпали. 
    
    ```text
    hw2-http
    hw2-grpc
    f46bc69e9cf0334e2f3fe4c6812fcaecd84567ec11fbe18ecdd294e4c3575398
    Запись gRPC сохранилась без изменений
    ```
    Теперь можно освободить имя контейнера:

    ```bash
    docker rm -f hw2-http
    ```

4. Проверить запуск без весов. Подключить пустой каталог вместо assets. В Git Bash путь к временному каталогу нужно преобразовать в формат Windows:

    ```bash
    empty_dir=$(mktemp -d)
    case "$(uname -s)" in
    MINGW*|MSYS*) empty_source=$(cygpath -am "$empty_dir") ;;
    *)            empty_source=$empty_dir ;;
    esac

    MSYS_NO_PATHCONV=1 docker run --rm \
    --mount "type=bind,source=$empty_source,target=/models,readonly" \
    hw2:model http

    rmdir "$empty_dir"
    ```

    Ожидаемая ошибка приложения - FileNotFoundError: Model files missing in /models. Если Docker выводит bind source path does not exist, сервис ещё не запускался и проверка не пройдена.

    ```text
    INFO:     Started server process [1]
    INFO:     Waiting for application startup.
    ERROR:    Traceback (most recent call last):
    File "/usr/local/lib/python3.13/site-packages/starlette/routing.py", line 654, in lifespan
        async with self.lifespan_context(app) as maybe_state:
                ~~~~~~~~~~~~~~~~~~~~~^^^^^
    File "/usr/local/lib/python3.13/contextlib.py", line 214, in __aenter__
        return await anext(self.gen)
            ^^^^^^^^^^^^^^^^^^^^^
    File "/app/service.py", line 30, in lifespan
        app.state.runner = ModelRunner()
                        ~~~~~~~~~~~^^
    File "/app/model.py", line 73, in __init__
        manifest = verify_model(model_dir)
    File "/app/model.py", line 55, in verify_model
        raise FileNotFoundError(f"Model files missing in {model_dir}")
    FileNotFoundError: Model files missing in /models

    ERROR:    Application startup failed. Exiting.
    ```

# Проверки

Полный набор тестов включал генерацию подписи, проверки обоих интерфейсов и два дополнительных теста. Предупреждение относится к использованию `httpx` в тестовом клиенте Starlette.

Оба теста проверяют CaptionInput - общий валидатор изображений для HTTP и gRPC.

- test_accepts_png_at_pixel_limit создаёт PNG размером 1024 × 1024 = 1 048 576 пикселей. Тест проверяет, что валидатор принимает изображение и сохраняет исходные байты. Он поймает ошибку на границе: если отклонять изображения при pixels >= MAX_PIXELS, допустимый PNG будет ошибочно отклонён.
- test_rejects_valid_gif создаёт исправный GIF размером 8 × 8 и ожидает ValidationError с сообщением Only JPEG and PNG. Маленький размер и корректное содержимое позволяют проверить именно ограничение формата. Тест поймает ошибку, если валидатор начнёт принимать любой файл, который умеет читать Pillow.


```bash
bash run_tools.sh pytest -q
```
```text
Resolved 50 packages in 20ms
Audited 47 packages in 15ms
............................                                             [100%]
=============================== warnings summary ===============================
../../venv/lib/python3.13/site-packages/fastapi/testclient.py:1
/venv/lib/python3.13/site-packages/fastapi/testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
from starlette.testclient import TestClient as TestClient  # noqa

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
28 passed, 1 warning in 26.21s
```

```text
Model download OK; all SHA-256 match
28 passed, 1 warning in 136.85s (0:02:16)
```

После запуска контейнеров HTTP и gRPC сообщили одну версию модели:

```text
{"ready":true,"model_version":"smolvlm-256m-7e3e67edbbed-caption-v1"}
gRPC ready model_version=smolvlm-256m-7e3e67edbbed-caption-v1
```

Попытка записи в подключённый каталог весов и запуск с пустым `/models` завершились кодом 1. Последние строки исключений:

```text
OSError: [Errno 30] Read-only file system: '/models/write-probe'
FileNotFoundError: Model files missing in /models
```

Вывод клиента для прямого вызова Python, HTTP и gRPC:

```text
cats-default: In this image we can see two cats on the couch.
bee-24: In this image there are flowers and plants.
candy-24: In this image we can see a hand with some objects on it.
cats-one-token: In
OK: 4 captions × Python/HTTP/gRPC; 6 shared invalid inputs + invalid HTTP base64
```

Для запроса `cats-default` из отчёта клиента строка ниже была прочитана дважды из `/logs/requests.jsonl`. Сначала её вернул исходный HTTP-контейнер, затем - новый HTTP-контейнер после удаления обоих сервисов и повторного подключения тома `hw2-logs`. Полные строки совпали.

```json
{"time": 1797118039.013332, "protocol": "grpc", "max_new_tokens": 24, "caption": "In this image we can see two cats on the couch.", "model_version": "smolvlm-256m-7e3e67edbbed-caption-v1", "request_id": "851679a01d3a491783613ae829056e20", "image_sha256": "03e3947df1ec190bbcc1f3cf47e56a5b60f9415be1ba072d1837d49380538b5c"}
```
