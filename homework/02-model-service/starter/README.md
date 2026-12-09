# ДЗ-2. Модель как сервис: Docker и gRPC

## Запуск

Команды выполняются в PowerShell из каталога `homework/02-model-service/starter`. Необходимо запустить Docker Desktop; для `run_tools.sh` нужен Bash.

Загрузка модели, генерация классов Protobuf и тестирование:

```powershell
bash run_tools.sh python download_model.py
bash run_tools.sh python -m grpc_tools.protoc -Iproto --python_out=. --grpc_python_out=. proto/predict.proto
bash run_tools.sh pytest -q
```

Результат тестирования (итог):

```text
28 passed
```

Сборка образа и запуск сервисов:

```powershell
docker build -t hw2:model .
docker volume create hw2-logs
docker run -d --name hw2-http --network hw2-network -p 127.0.0.1:8000:8000 --mount "type=bind,source=$PWD/../assets,target=/models,readonly" --mount type=volume,source=hw2-logs,target=/logs hw2:model http
docker run -d --name hw2-grpc --network hw2-network -p 127.0.0.1:50051:50051 --mount "type=bind,source=$PWD/../assets,target=/models,readonly" --mount type=volume,source=hw2-logs,target=/logs hw2:model grpc
```

Сеть `hw2-network` создаётся скриптом `run_tools.sh`. Проверка готовности:

```powershell
docker logs hw2-http
docker logs hw2-grpc
Invoke-RestMethod http://localhost:8000/health
```

HTTP вернул `ready = True`, gRPC вывел `gRPC ready`. Версия модели: `smolvlm-256m-7e3e67edbbed-caption-v1`.

## Проверка ответов

```powershell
bash run_tools.sh python check.py --http http://hw2-http:8000 --grpc hw2-grpc:50051 --report state/responses.json
```

Итог клиента:

```text
OK: 4 captions × Python/HTTP/gRPC; 6 shared invalid inputs + invalid HTTP base64
```

Для одинаковых входных данных подписи, версия модели и SHA-256 совпали. Идентификаторы сетевых запросов различаются. Некорректный ввод отклоняется обоими интерфейсами.

## Проверка хранения данных

### Защита весов от записи

```powershell
docker exec hw2-http touch /models/write-probe
```

```text
touch: cannot touch '/models/write-probe': Read-only file system
```

### Общий журнал и пересоздание контейнера

```powershell
docker exec hw2-http cat /logs/requests.jsonl
$id = (Get-Content state/responses.json -Raw | ConvertFrom-Json | Where-Object { $_.protocol -eq 'grpc' } | Select-Object -First 1).request_id
docker exec hw2-http cat /logs/requests.jsonl | Select-String -SimpleMatch $id
docker rm -f hw2-http hw2-grpc
docker run -d --name hw2-http --network hw2-network -p 127.0.0.1:8000:8000 --mount "type=bind,source=$PWD/../assets,target=/models,readonly" --mount type=volume,source=hw2-logs,target=/logs hw2:model http
docker exec hw2-http cat /logs/requests.jsonl | Select-String -SimpleMatch $id
docker rm -f hw2-http
```

В фактическом запуске журнал читался целиком. До удаления контейнеров в нём было восемь записей, после пересоздания HTTP-контейнера сохранились все восемь. Пример одной и той же записи gRPC из двух выводов:

До удаления:

```json
{"time":1796825494.5405383,"protocol":"grpc","max_new_tokens":24,"caption":"In this image we can see two cats on the couch.","model_version":"smolvlm-256m-7e3e67edbbed-caption-v1","request_id":"b2531e1d54904e349611f813812867df","image_sha256":"03e3947df1ec190bbcc1f3cf47e56a5b60f9415be1ba072d1837d49380538b5c"}
```

После пересоздания:

```json
{"time":1796825494.5405383,"protocol":"grpc","max_new_tokens":24,"caption":"In this image we can see two cats on the couch.","model_version":"smolvlm-256m-7e3e67edbbed-caption-v1","request_id":"b2531e1d54904e349611f813812867df","image_sha256":"03e3947df1ec190bbcc1f3cf47e56a5b60f9415be1ba072d1837d49380538b5c"}
```

### Запуск без модели

```powershell
$empty = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid().ToString()))
docker run --rm --mount "type=bind,source=$($empty.FullName),target=/models,readonly" hw2:model http
```

```text
FileNotFoundError: Model files missing in /models
ERROR:    Application startup failed. Exiting.
```

## Собственные тесты

- `test_exact_pixel_limit`: проверяет, что PNG размером 1024 × 1024 пикселей принимается. Ловит ошибку, при которой допустимая верхняя граница ошибочно исключается.
- `test_unsupported_gif`: проверяет отклонение корректного GIF. Ловит отсутствие проверки допустимого формата изображения.

## Особенности реализации

HTTP передаёт изображение в base64 внутри JSON, gRPC — в виде байтов Protobuf. Оба обработчика используют `CaptionInput` и `ModelRunner`. Отсутствующий лимит передаётся как `None` (модель использует 24 токена), а явный ноль является ошибкой. Веса подключены через bind mount только для чтения, чтобы не включать их в образ. Журнал хранится в общем именованном томе, который сохраняется при удалении контейнеров.

## Использование ИИ

ChatGPT использовался для объяснения архитектуры, подготовки кода обработчиков, Dockerfile, дополнительных тестов и команд PowerShell, а также оформления отчёта. Я самостоятельно выполнил команды, запустил тесты, собрал образ, проверил оба сервиса клиентом, защиту каталога модели от записи, сохранность журнала и отказ запуска без весов.
