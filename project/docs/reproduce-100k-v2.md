# Проверка полного индекса в отдельном окружении

Статус: в новом Python-окружении прошли 36 тестов, включая CUDA-тест.
Сохранён сетевой отчёт `triton-check-100k-v2-clean.json` с `passed=true`,
100 000 снимков и Hit@5=0,75.
11 декабря при просмотре журнала сборки обнаружен конфликт NumPy с пакетом
`tritonserver`: серверная версия изменена на 1.26.4, добавлен `pip check`
при сборке. После этой правки мы повторили сетевые проверки и получили отчёт:
`triton-check-100k-v2-clean-numpy126.json`, `passed=true`, 100 000 снимков,
9/12 попаданий и обе проверки обработки неправильного входа успешны.
Основной путь получения данных и сборки индекса описан в [README](../README.md).
Все команды выполняются по одной в PowerShell из корня `project`.
При ошибке сначала разберём вывод команды, затем продолжим.

## Что проверяется

Новое окружение Python 3.12, установка проекта обычным пакетом (без editable),
заново собранный образ и пересозданный контейнер, загрузка готового индекса,
повторное кодирование исходных фотографий и обе сетевые проверки.
Используются существующие исходные фотографии, веса в кеше и артефакты.
Проверка выполнена на том же компьютере с готовым индексом.

Требования: Python 3.12, Docker Desktop с Linux containers, NVIDIA GPU с
драйвером для CUDA-сборки PyTorch, доступ к Python-репозиториям и реестру образов.
Для текущего CUDA-индекса клиент использует CUDA. Сервер и FAISS работают на CPU.

Нужны следующие локальные каталоги:

- `data/raw/official/Stanford_Online_Products` — исходные фотографии и метаданные;
- `artifacts/catalog-100k-v2` — каталог и запросы;
- `artifacts/index-100k-v2` — индекс и его манифест;
- `.cache/huggingface` — кеш весов, либо доступ для их скачивания.

## Отдельное Python-окружение

Создадим отдельное окружение. Если `.venv-repro` уже существует, выберем
новое имя и заменим его во всех командах.

```powershell
py -3.12 -m venv .venv-repro
```

Все команды используют явный путь к Python нового окружения.

Установить клиент, CUDA-сборки PyTorch и тесты из общего файла:

```powershell
.\.venv-repro\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-repro\Scripts\python.exe -m pip check
```

Файл устанавливает и зависимости, и сам проект. Этот единый способ установки
добавлен после успешной проверки окружения с отдельными командами; его повторная
проверка ещё не выполнена. Версии основных библиотек закреплены.

```powershell
.\.venv-repro\Scripts\python.exe -c "import torch, product_search; print(product_search.__file__); print(torch.__version__); print(torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0)); x=torch.ones((32,32),device='cuda'); print((x@x)[0,0].item())"
.\.venv-repro\Scripts\python.exe -m pytest -v --tb=short
```

Ожидаем путь пакета внутри `.venv-repro`, CUDA-сборку PyTorch, имя GPU,
число `32.0` и успешные тесты, включая GPU-тест.

## Сборка и пересоздание контейнера

```powershell
$env:SOP_INDEX_DIR = "./artifacts/index-100k-v2"
docker compose --progress plain build --no-cache triton
docker compose up -d --force-recreate --wait triton
docker compose logs --tail 60 triton
```

`--no-cache` повторяет слои сборки; базовый образ и кеш Python-загрузок могут
оставаться локальными. Индекс монтируется только для чтения. Ожидаем `healthy`,
модель `READY` и `Loaded FAISS once: 100000 vectors, D=384` с хешем
`e360f5596a9887822d8b31a75cd13b2b1c1c077f12dde52794ac9b244b7f9e43`.

Сервер использует NumPy 1.26.4, совместимый с ограничением `numpy<2`
пакета `tritonserver` в базовом образе. Клиент остаётся на NumPy 2.2.6.
Проверка `pip check` при сборке должна завершиться успешно. После изменения
серверных зависимостей использовать новое имя отчёта, например
`artifacts/triton-check-100k-v2-clean-numpy126.json`.

## Сетевые проверки из нового окружения

```powershell
.\.venv-repro\Scripts\python.exe -m product_search.triton_client check --prepared artifacts/catalog-100k-v2 --index artifacts/index-100k-v2 --output artifacts/triton-check-100k-v2-clean-numpy126.json
```

Ожидаем `passed: true`, `catalog_size: 100000`, `hits: 9`, `query_count: 12`,
`hit_at_5: 0.75`, `wrong_dimension_rejected: true`,
`valid_request_after_error: true`. Если результаты отличаются, изучим новый отчёт.
Существующие отчёты защищены
от перезаписи; для повторной попытки указать новое имя `--output`.

Сохранить состав успешно проверенного окружения:

```powershell
.\.venv-repro\Scripts\python.exe -m pip freeze --all | Set-Content -Encoding utf8 artifacts/environment-clean.txt
docker stats --no-stream project-triton-1
```

`environment-clean.txt` сохраняет состав проверенного окружения, включая
локальный путь установленного проекта. Для установки используем `requirements.txt`.
При сдаче передаём ссылку на репозиторий и хеш коммита.
