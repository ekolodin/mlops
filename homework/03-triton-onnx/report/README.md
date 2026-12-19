# Отчёт HW03 — MobileNetV3 Small, ONNX, Triton

## Выбор модели и контракт

- Hugging Face: [`timm/mobilenetv3_small_100.lamb_in1k`](https://huggingface.co/timm/mobilenetv3_small_100.lamb_in1k/tree/76b303ec28c466e9df37f4745dfb7aef20ab87ae), revision `76b303ec28c466e9df37f4745dfb7aef20ab87ae`.
- Извлекается pooled-вектор перед классификатором (`forward_features` → `forward_head(pre_logits=True)`), исходная размерность `D=1024`; вход `[B, 3, 224, 224]`, выход `[B, 1024]`.
- Предобработка: RGB, bicubic resize короткой стороны до 256 (crop_pct=0.875), center crop 224×224, значения `/255`, нормализация ImageNet mean `(0.485, 0.456, 0.406)` и std `(0.229, 0.224, 0.225)`.
- Экспорт: `torch.onnx.export(dynamo=True, dynamic_shapes=...)`, opset 18, `eval()`. До проверки граф проходит `onnx.checker`.

## Версии и воспроизводимые команды

Полный набор зависимостей и точные версии зафиксированы в ../requirements-export.txt. Целевая база сервера в Dockerfile.triton — закреплённый заданием nvcr.io/nvidia/tritonserver:25.08-py3; Python backend использует Pillow из ../requirements-triton-container.txt. Для проверки без NGC собран официальный публичный образ NVIDIA ghcr.io/nvidia/deepstream@sha256:9f4c1d3d31a553bb4bb8a11bd45b285dd8a66fcf29cdb25787fd4ceb04284706. NVIDIA указывает для его x86-варианта Triton Server 2.67.0 / контейнер 26.03 и Ubuntu 24.04 ([DeepStream Quickstart](https://docs.nvidia.com/deepstream/text/DS_Quickstart)). Поэтому фактическая Triton-проверка ниже относится к 2.67.0; конфигурация по умолчанию для курса остаётся на 25.08. Для измерений без NGC использован официальный NVIDIA perf-analyzer==2.61.0, опубликованный на PyPI и установленный в отдельном образе на том же GHCR digest ([инструкция NVIDIA](https://github.com/triton-inference-server/perf_analyzer/blob/main/docs/install.md)). Контрольный JPEG синтетический, скачивание внешнего датасета не требуется.

В проверенном окружении: CPython 3.12.16, PyTorch 2.14.1+cpu, timm 1.0.31, ONNX 1.23.2, ONNX Runtime 1.32.0, NumPy 2.5.5, THOP 0.1.1.post2209072238.

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r requirements-export.txt
.\.venv\Scripts\Activate.ps1
python .\generate_fixture.py
python .\export.py
python .\compute_roofline.py
python -m unittest discover -s tests -v
.\scripts\start-triton.ps1 -BaseImage "ghcr.io/nvidia/deepstream@sha256:9f4c1d3d31a553bb4bb8a11bd45b285dd8a66fcf29cdb25787fd4ceb04284706" -Image "hw03-triton:26.03"
python .\sanity_check.py
.\scripts\run-perf.ps1 -Analyzer PyPI
.\scripts\stop-triton.ps1
```

## 1. Проверка экспорта

| B | Вход | Выход | max abs error | Допуск |
|---:|---|---|---:|---|
| 1 | `[1, 3, 224, 224]` | `[1, 1024]` | `8.7023e-06` | `rtol=1e-3`, `atol=1e-4` |
| 4 | `[4, 3, 224, 224]` | `[4, 1024]` | `6.5565e-06` | `rtol=1e-3`, `atol=1e-4` |

Для обоих батчей `check_export.py` подтвердил `allclose`. Один и тот же ONNX-файл проверен при B=1 и B=4; `onnx.checker.check_model(full_check=True)` прошёл, первая ось входа и выхода в графе динамическая. Полный вывод — в `export_results.json`.

## 2. Вычисления и Roofline

THOP для embedding forward при B=1 сообщил **55,515,200 MACs**, то есть **111,030,400 FLOPs** при двух FLOP на MAC, и 1,505,744 параметра активного пути. В стандартных hooks задействованы 53 Conv2d, 14 ReLU и один AdaptiveAvgPool2d; Sequential — контейнер. Классификатор не вызывается (`pre_logits=True`); Hardswish, Hardsigmoid, блоки BatchNormAct2d и residual additions THOP напрямую не считает. Поэтому число THOP — оценка, а не полный счёт всех элементарных операций.

`compute_roofline.py` создал `roofline.csv`: вручную посчитаны все 53 Conv2d — 11 depthwise, 41 pointwise 1×1 и одна пространственная свёртка. Ниже FLOP/байт агрегированы внутри каждого типа для всех его слоёв.

| Тип слоёв | B | FLOP | Трафик, байт | FLOP/байт | Ограничение A10 |
|---|---:|---:|---:|---:|---|
| Depthwise, 11 слоёв | 4 | 59,684,352 | 20,078,944 | 2.97 | память |
| Depthwise, 11 слоёв | 32 | 477,474,816 | 158,991,200 | 3.00 | память |
| Depthwise, 11 слоёв | 128 | 1,909,899,264 | 635,261,792 | 3.01 | память |
| Depthwise, 11 слоёв | 512 | 7,639,597,056 | 2,540,344,160 | 3.01 | память |
| Pointwise 1×1, 41 слой | 4 | 340,854,784 | 27,590,400 | 12.35 | память |
| Pointwise 1×1, 41 слой | 32 | 2,726,838,272 | 180,324,352 | 15.12 | память |
| Pointwise 1×1, 41 слой | 128 | 10,907,353,088 | 703,983,616 | 15.49 | память |
| Pointwise 1×1, 41 слой | 512 | 43,629,412,352 | 2,798,620,672 | 15.59 | память |
| Пространственная свёртка, 1 слой | 4 | 43,352,064 | 5,621,440 | 7.71 | память |
| Пространственная свёртка, 1 слой | 32 | 346,816,512 | 44,959,424 | 7.71 | память |
| Пространственная свёртка, 1 слой | 128 | 1,387,266,048 | 179,832,512 | 7.71 | память |
| Пространственная свёртка, 1 слой | 512 | 5,549,064,192 | 719,324,864 | 7.71 | память |

Для Conv2d с входом `[B,Cin,Hin,Win]`, выходом `[B,Cout,Hout,Wout]`, группами `g` и ядром `Kh×Kw`:

```text
MAC = B × Hout × Wout × Cout × (Cin/g) × Kh × Kw
FLOP = 2 × MAC
bytes = 4 × (B×Cin×Hin×Win + весы + B×Cout×Hout×Wout)
AI = FLOP / bytes
```

В трафик включены одно чтение входа и весов и одна запись выхода каждой свёртки. Не моделируются повторное использование кэшем, межслойное переиспользование активаций, fused-операции и время запуска ядер. THOP отдельно сообщает свой счётчик для полной модели; он не заменяет ручной расчёт.

По [спецификации NVIDIA A10](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a10/pdf/datasheet-new/nvidia-a10-datasheet.pdf) FP32 peak = 31.2 TFLOP/s, bandwidth = 600 GB/s; ridge point = `31.2e12 / 600e9 = 52 FLOP/byte`. Слой ниже порога ограничен памятью в Roofline-модели, выше — вычислениями.

Для одного слоя `backbone.conv_head` вход `[576,1,1]` умножается на 576×1024 весов, выход `[1024,1,1]`. Его AI: 1.98, 14.72, 47.51 и 107.16 FLOP/байт для B=4, 32, 128 и 512. При малом batch чтение фиксированных весов составляет значительную долю трафика; с ростом B весы используются повторно для большего числа изображений и амортизируются. По этому упрощённому Roofline-расчёту слой memory-bound вплоть до B=128 и compute-bound при B=512. Остальные агрегированные типы остаются ниже 52 FLOP/байт и при B=512.

## 3. Triton

model_repository/ содержит три модели: preprocess (Python backend, BYTES → FP32), mobilenet_onnx (ONNX Runtime, KIND_CPU) и image_embedding (ensemble). Во всех конфигурациях максимум batch равен 1. Число инстансов фиксировано: 4 CPU-инстанса на каждом подэтапе.

Docker Desktop 4.101.0 с Linux/amd64 engine работает. У пользователя нет NGC-аккаунта; анонимный pull nvcr.io/nvidia/tritonserver:25.08-py3 получил 403. Вместо него для живой проверки использован официальный публичный NVIDIA DeepStream/Triton образ с закреплённым GHCR digest из раздела версий. Он содержит ONNX Runtime и Python backends; Dockerfile установил закреплённый Pillow. Сервер объявил Triton 2.67.0, все три модели получили статус READY, /v2/models/image_embedding/ready ответил успешно. /v2/models/image_embedding подтвердил вход BYTES [-1,1] и выход FP32 [-1,1024].

sanity_check.py выполнил 8 прогревочных запросов и сравнил ответ ensemble с локальной предобработкой и тем же ONNX-файлом: форма [1,1024], max_abs_error=0.000e+00. Отдельная локальная проверка pipeline на том же fixtures/sample.jpg совпала с PyTorch с ошибкой 8.583e-06 (local_pipeline_results.json); unit-проверки предобработки сверяют её с timm.data.create_transform при atol=1e-6.

## 4. Измерение нагрузки

inputs.json содержит один и тот же JPEG как Triton STRING. После прогрева выполнен perf_analyzer 2.61.0: batch size 1, HTTP, concurrency 1 и 4, p95, окно стабилизации 10 секунд, максимум 20 окон. Результаты записаны в [perf_results.csv](perf_results.csv).

| Устройство и сервер | Concurrency | Throughput, объектов/с | Client p95, мс |
|---|---:|---:|---:|
| CPU, Triton 2.67.0 | 1 | 120.081 | 9.034 |
| CPU, Triton 2.67.0 | 4 | 308.874 | 13.915 |

При четырёх параллельных клиентах суммарная пропускная способность выросла в 2.57 раза, а клиентский p95 увеличился на 4.881 мс (примерно 54%). То есть сервис обработал заметно больше объектов в секунду, при этом задержка отдельного запроса стала выше. Обе строки получены в одном стабилизированном запуске с одинаковыми входом, моделью и числом инстансов. scripts/run-perf.ps1 проверяет наличие обеих concurrency-строк и не заменяет итоговый CSV частичным результатом.

## Ограничения и проверка результата

Заданный курсом NGC-контейнер 25.08 не запускался из-за отсутствия NGC-доступа; код сохраняет его как базу по умолчанию. Живой серверный тест и метрики воспроизводимы на официальном публичном Triton 2.67.0, но их версия отличается от образа курса. Тесты, численные ошибки экспорта, Roofline, локальный pipeline, Triton /ready, HTTP sanity и perf CSV проверены командами из этого решения. Внешние модели и сервисы в вычислениях не использовались; контрольное изображение синтетическое.

ИИ помог подготовить чек-лист по открытому тексту задания и провести раннюю проверку конфигураций. Численные результаты и итоговую работоспособность проверили локальные исполняемые скрипты, тесты и HTTP-запросы.
