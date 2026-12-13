# ДЗ-3: ONNX и Triton

Модель — [MobileNetV3 Small](https://huggingface.co/timm/mobilenetv3_small_100.lamb_in1k), ревизия `76b303ec28c466e9df37f4745dfb7aef20ab87ae`. Классификатор удалён, выход — FP32-вектор размерности 1024. Вход — base64 JPEG; предобработка: EXIF, RGB, bicubic resize до 256 по короткой стороне, центральный crop 224×224, нормализация ImageNet.

Python 3.13, PyTorch 2.10.0+cpu, torchvision 0.25.0+cpu, timm 1.0.24, ONNX 1.20.1, onnxscript 0.6.2, ONNX Runtime 1.24.2, THOP 2.0.18, Pillow 12.1.0, NumPy 2.5.4, tritonclient 2.60.0. Сервер: Triton 25.08 / 2.60.0, Pillow 11.3.0.

## Экспорт

`torch.onnx.export`: `dynamo=True`, динамический batch, `PIXELS → EMBEDDING`, opset 18. Один файл ONNX проверен на одинаковых входах PyTorch и ONNX Runtime:

| Batch | Форма выхода | Максимальная ошибка |
|---:|---|---:|
| 1 | (1, 1024) | 3.69548798e-6 |
| 4 | (4, 1024) | 1.52587891e-5 |

## FLOP и Roofline

THOP для `[1, 3, 224, 224]`: 55 486 400 MAC свёрток и 28 800 операций adaptive average pooling. При двух FLOP на MAC — **111 001 600 FLOP** для учтённых операций; часть активаций и элементных операций не учтена.

Для входа `[B,Cin,H,W]`, выхода `[B,Cout,Hout,Wout]` и ядра `[Cout,Cin/groups,Kh,Kw]`:

```text
FLOP = 2 × B × Cout × Hout × Wout × (Cin/groups) × Kh × Kw
bytes = 4 × (B × Cin × H × W + Cout × (Cin/groups) × Kh × Kw
             + B × Cout × Hout × Wout)
интенсивность = FLOP / bytes
```

FP32, одно чтение входа и весов, одна запись выхода; промежуточные буферы и кэш не учитываются. Расчёты для обычной, depthwise и pointwise свёрток при B=4, 32, 128, 512 — в [roofline.csv](roofline.csv). Для [NVIDIA A10](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a10/pdf/datasheet-new/nvidia-a10-datasheet.pdf) порог 31.2 TFLOP/s / 600 GB/s = **52 FLOP/байт**; выбранные слои ниже него, поэтому по модели Roofline ограничены памятью. У depthwise интенсивность растёт с 6.152 при B=4 до 6.249 при B=512: вес распределяется на больший batch, а затраты на вход и выход растут вместе с batch.

## Triton и нагрузка

WSL2, AMD Ryzen 9 9950X3D, CPU; один экземпляр энкодера и предобработки, два потока ONNX Runtime. `/v2/models/ensemble/ready` — HTTP 200. После пяти прогревочных запросов `sanity_check.py`: `shape=(1, 1024), max_abs_error=0` относительно локальной предобработки и ONNX Runtime.

HTTP, batch 1, одинаковый JPEG и настройки; полные данные — [results.csv](results.csv).

| Одновременных запросов | Объектов/с | Клиентский p95, мс |
|---:|---:|---:|
| 1 | 220.287 | 4.994 |
| 4 | 291.946 | 14.652 |

При четырёх запросах throughput вырос на 32.5%, p95 — в 2.93 раза: сервис обработал больше запросов в секунду, но каждый клиент ждал дольше.

## Воспроизведение

Команды из `homework/03-triton-onnx` на Linux/WSL с Docker. `export.py` загружает веса указанной ревизии.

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
curl -f http://127.0.0.1:8500/v2/models/ensemble/ready
docker run --rm --network hw03-network --entrypoint python \
  -v "$PWD:/workspace" -w /workspace hw03-export sanity_check.py
docker run --rm --network hw03-network -v "$PWD:/workspace" -w /workspace \
  --entrypoint perf_analyzer hw03-export \
  -m ensemble -i http -u hw03-triton:8000 -b 1 --input-data inputs.json \
  --concurrency-range 1:4:3 --percentile=95 -f report/results.csv
```

Дождитесь готовности ансамбля перед `sanity_check.py`.
