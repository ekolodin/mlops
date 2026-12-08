# HW03: MobileNetV3, ONNX и Triton

## Модель и предобработка

Энкодер — [timm/mobilenetv3_small_100.lamb_in1k](https://huggingface.co/timm/mobilenetv3_small_100.lamb_in1k), ревизия `76b303ec28c466e9df37f4745dfb7aef20ab87ae`. Веса загружаются по этой ревизии; классификатор заменён на Identity (`reset_classifier(0)`), выход перед классификатором — FP32-вектор из 1024 координат. Модель переведена в `eval()`.

Вход ансамбля — base64 JPEG. Предобработка: EXIF-ориентация, RGB, bicubic resize короткой стороны до 256, центральный crop 224×224, перевод в [0,1] и нормализация ImageNet (`mean=[.485,.456,.406]`, `std=[.229,.224,.225]`), результат NCHW. На контрольном JPEG результат предобработки сверяется с `timm.data.create_transform`: максимальная ошибка **0**. Изображение `sample.jpg` взято из выданных материалов ДЗ-2 ([источник](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/bee.jpg)).

## Экспорт

Использованы Python 3.13, PyTorch 2.10.0+cpu, torchvision 0.25.0+cpu, timm 1.0.24, ONNX 1.20.1, onnxscript 0.6.2, ONNX Runtime 1.24.2, THOP 2.0.18, Pillow 12.1.0, NumPy 2.5.4 и tritonclient 2.60.0. Прямые зависимости, кроме NumPy, зафиксированы в `Dockerfile.export`; транзитивные версии могут измениться. В серверном образе используется Pillow 11.3.0.

Выполнен экспорт `torch.onnx.export(..., dynamo=True, dynamic_shapes=...)`, имена `PIXELS` → `EMBEDDING`. Один и тот же файл проверен на одинаковых входах в PyTorch и ONNX Runtime:

Проверенный ONNX: SHA-256 `4c68da5dd0c86ac7f69ebe2e6aecf650c1947d06c5809d47414b3f99258fb8d6`, opset 18. `onnx.checker.check_model(..., full_check=True)` ошибок не обнаружил.
Отдельно сборка из `python:3.13.12-slim` и экспорт в чистом каталоге повторили указанные ошибки и SHA-256; клиент из этого окружения также прошёл `sanity_check.py`.

| Batch | Форма | Максимальная абсолютная ошибка |
|---:|---|---:|
| 1 | (1, 1024) | 3.69548798e-6 |
| 4 | (4, 1024) | 1.52587891e-5 |

## FLOP и Roofline

Для B=1 и входа `[1, 3, 224, 224]` THOP выдал `55 515 200` условных операций и `1 505 744` параметров. Из этих операций свёртки составляют `55 486 400` MAC; остальные `28 800` — операции учтённого adaptive average pooling. THOP зарегистрировал свёртки и adaptive average pool; ReLU получил нулевую стоимость, а часть активаций/элементных операций не учтена. При 2 FLOP на MAC оценка покрытых операций — `2 × 55 486 400 + 28 800 = 111 001 600 FLOP`. Это приближение, не полная стоимость модели.

Для трёх представительных типов свёрток (обычная, depthwise, pointwise) таблица точных чисел для B=4, 32, 128, 512 сформирована скриптом `roofline.py`: [roofline.csv](roofline.csv). Для свёртки вход `[B,Cin,H,W]`, выход `[B,Cout,Hout,Wout]`, ядро `[Cout,Cin/groups,Kh,Kw]`:

```text
FLOP = 2 × B × Cout × Hout × Wout × (Cin/groups) × Kh × Kw
bytes = 4 × (B × Cin × H × W + Cout × (Cin/groups) × Kh × Kw
             + B × Cout × Hout × Wout)
intensity = FLOP / bytes
```

Считается одно чтение входа и весов и одна запись выхода, FP32; bias, кэш, повторные чтения, промежуточные буферы и другие операции не включены. Конкретные формы представлены в CSV. По [спецификации A10](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a10/pdf/datasheet-new/nvidia-a10-datasheet.pdf) пиковая обычная FP32-производительность — 31.2 TFLOP/s, память — 600 GB/s; порог равен 52 FLOP/байт. Все выбранные слои ниже порога и по этой идеализированной модели ограничены памятью. Для depthwise интенсивность растёт с 6.152 при B=4 до 6.249 при B=512: вес загружается один раз на больший батч, но затраты на вход и выход тоже растут, поэтому выигрыш насыщается. Это теоретическая оценка для A10, а не измерение фактического сервиса на CPU.

## Проверка и нагрузка Triton

Использован сервер NVIDIA Triton 25.08 / 2.60.0 в Docker, WSL2 Linux x86_64 на AMD Ryzen 9 9950X3D; энкодер — `KIND_CPU`, один экземпляр, два потока ONNX Runtime. Предобработка — один CPU-экземпляр Python backend. Наличие RTX 4080 на хосте на этот тест не влияет: GPU в контейнер не передана. Предупреждения Triton об отсутствии CUDA-драйвера для GPU и pinned memory не помешали CPU-инференсу.

Проверка `/v2/models/ensemble/ready` вернула HTTP 200; все три модели `READY`. `sanity_check.py` пять раз вызвал ансамбль на `sample.jpg` и сравнил его ответ с локальной предобработкой и ONNX Runtime: `Sanity OK: shape=(1, 1024), max_abs_error=0`. Тот же вызов служил прогревом перед нагрузкой.

`perf_analyzer` 2.60.0, HTTP, один и тот же JPEG, batch 1, одно и то же число экземпляров и настройки сервера. [Полный CSV](results.csv) содержит значения p95 в микросекундах; в таблице ниже они переведены в миллисекунды:

| Одновременных запросов | Пропускная способность, объектов/с | Клиентский p95, мс |
|---:|---:|---:|
| 1 | 220.287 | 4.994 |
| 4 | 291.946 | 14.652 |

В этом прогоне при четырёх одновременных запросах throughput вырос примерно на 32.5%, а клиентский p95 — примерно в 2.93 раза. Среднее время в очереди preprocessor по детализации perf_analyzer выросло с 0.037 до 9.161 мс; это согласуется с тем, что один экземпляр предобработки обслуживает запросы последовательно. Это наблюдение для данной машины и одного прогона, а не универсальная оценка Triton.

## Воспроизведение

Команды выполняются из `homework/03-triton-onnx` на Linux/WSL с Docker. Экспорт и сервер используют отдельные контейнеры; сгенерированный ONNX и кэш весов не попадают в Git. Первая сборка и загрузка образов требуют сети и свободного места.

```bash
docker build -f Dockerfile.export -t hw03-export .
docker run --rm --entrypoint python -v "$PWD:/workspace" \
  -v hw03-hf-cache:/cache -w /workspace hw03-export export.py
docker run --rm --entrypoint python -v "$PWD:/workspace" \
  -w /workspace hw03-export roofline.py
docker run --rm --entrypoint python -v "$PWD:/workspace" \
  -w /workspace hw03-export prepare_input.py

docker build -t hw03-triton-image .
docker network inspect hw03-network >/dev/null 2>&1 || docker network create hw03-network
docker run -d --name hw03-triton --network hw03-network -p 127.0.0.1:8500:8000 \
  --mount type=bind,source="$PWD/model_repository",target=/models,readonly \
  hw03-triton-image tritonserver --model-repository=/models
# Дождаться успешного ответа, затем выполнить сравнение и прогрев.
curl -f http://127.0.0.1:8500/v2/models/ensemble/ready
docker run --rm --network hw03-network --entrypoint python \
  -v "$PWD:/workspace" -w /workspace hw03-export sanity_check.py

docker run --rm --network hw03-network -v "$PWD:/workspace" -w /workspace \
  --entrypoint perf_analyzer hw03-export \
  -m ensemble -i http -u hw03-triton:8000 -b 1 --input-data inputs.json \
  --concurrency-range 1:4:3 --percentile=95 -f report/results.csv
```

Внешний порт выбран 8500; внутри сети Docker клиент обращается к `hw03-triton:8000`. Веса и ONNX не коммитятся. Операции выполнял ИИ; перед сдачей автору нужно указать, какие части он проверил самостоятельно.
