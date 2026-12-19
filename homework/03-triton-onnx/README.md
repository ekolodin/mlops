# MLOps HW03 — MobileNetV3 в ONNX и Triton

Решение задания [03-triton-onnx](https://github.com/ekolodin/mlops/tree/main/homework/03-triton-onnx). Выбран `timm/mobilenetv3_small_100.lamb_in1k`; веса загружаются по закреплённому commit SHA. Модель возвращает pooled pre-logits вектор размера 1024 для каждого изображения.

## Запуск в Windows PowerShell

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r requirements-export.txt
.\.venv\Scripts\Activate.ps1
python .\generate_fixture.py
python .\export.py
python .\compute_roofline.py
python -m unittest discover -s tests -v
```


Для Triton нужен запущенный Docker Desktop с Linux containers. По умолчанию Dockerfile.triton использует закреплённый в задании nvcr.io/nvidia/tritonserver:25.08-py3. Этот NGC-образ не скачивается анонимно. Для локальной проверки без NGC можно использовать официальный публичный образ NVIDIA DeepStream с Triton 2.67.0; ниже закреплён его GHCR digest, а отличие версии отражено в отчёте:

    .\scripts\start-triton.ps1 -BaseImage 'ghcr.io/nvidia/deepstream@sha256:9f4c1d3d31a553bb4bb8a11bd45b285dd8a66fcf29cdb25787fd4ceb04284706' -Image 'hw03-triton:26.03'
    python .\sanity_check.py
    .\scripts\run-perf.ps1 -Analyzer PyPI
    .\scripts\stop-triton.ps1

start-triton.ps1 принимает параметры BaseImage и Image, собирает образ, запускает сервер и ждёт /v2/models/image_embedding/ready. sanity_check.py прогревает сервер восемью запросами и сравнивает ответ с локальной предобработкой и тем же ONNX-файлом. run-perf.ps1 по умолчанию использует SDK 25.08; параметр Analyzer PyPI собирает отдельный образ с официальным пакетом NVIDIA perf-analyzer==2.61.0. Скрипт сохраняет CSV только если в нём есть результаты concurrency 1 и 4. Docker CLI per-user установки скрипты находят автоматически.

## Состав

- `export.py`, `encoder.py`, `settings.py` — загрузка закреплённых весов, экспорт с динамической осью батча и проверки при B=1/4.
- `check_export.py` — функция проверки, приложенная к заданию.
- `compute_roofline.py`, `roofline.py` — THOP для полного энкодера и ручные оценки Conv2d по типам слоёв.
- `model_repository/` — Python-предобработка, ONNX Runtime encoder и ансамбль Triton.
- `fixtures/sample.jpg`, `inputs.json` — синтетический контрольный пример и вход `perf_analyzer`.
- `check_local_pipeline.py`, `sanity_check.py`, `scripts/` — сверка локального ONNX, сервера и повторяемые команды запуска/замера.
- `report/` — численные проверки экспорта, таблицы Roofline и итоговый отчёт.

В Git не добавлять веса и `model.onnx`: экспорт создаёт файл в `model_repository/mobilenet_onnx/1/`, а `.gitignore` исключает его. Конфиги и исходники остаются в репозитории.
