# ДЗ 3

Взял MobileNetV3 Small (timm). Эмбеддинг до классификатора, размерность 1024

Версии python 3.13.5, torch 2.15.0, timm 1.0.32, onnx 1.23.2, onnxruntime 1.32.0, ultralytics-thop 2.2.5, tritonclient 2.75.0, Triton 25.08

## Команды
```
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install timm onnx onnxscript onnxruntime ultralytics-thop numpy pillow "tritonclient[http]" huggingface_hub

.venv/bin/python export.py
.venv/bin/python flops.py

docker build -t hw3-triton .
docker network create hw3-network
docker run -d --name hw3-triton --network hw3-network --shm-size=1g -p 127.0.0.1:8000:8000 \
  -v $PWD/model_repository:/models:ro hw3-triton tritonserver --model-repository=/models --disable-auto-complete-config
curl -f localhost:8000/v2/models/ensemble/ready
.venv/bin/python sanity_check.py

docker run --rm --network hw3-network -v $PWD:/work -w /work nvcr.io/nvidia/tritonserver:25.08-py3-sdk \
  perf_analyzer -m ensemble -i http -u hw3-triton:8000 -b 1 --input-data inputs/inputs.json \
  --concurrency-range 1:4:3 --percentile=95 --measurement-interval 10000 --stability-percentage 20 -f report/results.csv
```
Веса скачиваются при экспорте

## Экспорт
Максимальная абсолютная ошибка между PyTorch и ONNX
- батч 1, 1.17e-05
- батч 4, 1.60e-05

## Вычисления
THOP на входе 1 3 224 224 посчитал свёртки, BatchNorm и пулинг. Активации он считает нулём
```
Conv2d 55 486 400 MAC
BatchNorm 5 651 072 ops
AdaptiveAvgPool2d 28 800 ops
```
MAC это два FLOP, но только у свёрток. Остальное не удваивал. Свёртки 2 × 55 486 400 = 110 972 800, плюс 5 679 872. Итого 116 652 672 FLOP

Формулы, FP32, 4 байта, один раз читаю вход и веса, один раз пишу выход
- свёртка FLOP = 2 · B · Hout · Wout · Cout · (Cin / groups) · k²
- свёртка байт = 4 · (B · Cin · Hin · Win + Cout · (Cin / groups) · k² + B · Cout · Hout · Wout)
- BatchNorm с Hardswish FLOP = 7 · N, байт = 8 · N, N = B · C · H · W

Порог A10 31.2 TFLOPS / 600 GB/s = 52 FLOP/байт

| Слой и формы | B | FLOP | Трафик, байт | FLOP/байт | Ограничение на A10 |
|---|---:|---:|---:|---:|---|
| conv_stem: Conv 3x3 3->16, 224x224->112x112 | 4 | 4.335e+07 | 5.621e+06 | 7.7 | память |
| conv_stem: Conv 3x3 3->16, 224x224->112x112 | 32 | 3.468e+08 | 4.496e+07 | 7.7 | память |
| conv_stem: Conv 3x3 3->16, 224x224->112x112 | 128 | 1.387e+09 | 1.798e+08 | 7.7 | память |
| conv_stem: Conv 3x3 3->16, 224x224->112x112 | 512 | 5.549e+09 | 7.193e+08 | 7.7 | память |
| blocks.1.0.conv_pw: Conv 1x1 16->72, 56x56->56x56 | 4 | 2.890e+07 | 4.420e+06 | 6.5 | память |
| blocks.1.0.conv_pw: Conv 1x1 16->72, 56x56->56x56 | 32 | 2.312e+08 | 3.533e+07 | 6.5 | память |
| blocks.1.0.conv_pw: Conv 1x1 16->72, 56x56->56x56 | 128 | 9.248e+08 | 1.413e+08 | 6.5 | память |
| blocks.1.0.conv_pw: Conv 1x1 16->72, 56x56->56x56 | 512 | 3.699e+09 | 5.652e+08 | 6.5 | память |
| blocks.1.0.conv_dw: Conv depthwise 72->72, 56x56->28x28 | 4 | 4.064e+06 | 4.518e+06 | 0.9 | память |
| blocks.1.0.conv_dw: Conv depthwise 72->72, 56x56->28x28 | 32 | 3.251e+07 | 3.613e+07 | 0.9 | память |
| blocks.1.0.conv_dw: Conv depthwise 72->72, 56x56->28x28 | 128 | 1.301e+08 | 1.445e+08 | 0.9 | память |
| blocks.1.0.conv_dw: Conv depthwise 72->72, 56x56->28x28 | 512 | 5.202e+08 | 5.780e+08 | 0.9 | память |
| blocks.3.0.conv_dw: Conv depthwise 120->120, 14x14->14x14 | 4 | 4.704e+06 | 7.646e+05 | 6.2 | память |
| blocks.3.0.conv_dw: Conv depthwise 120->120, 14x14->14x14 | 32 | 3.763e+07 | 6.033e+06 | 6.2 | память |
| blocks.3.0.conv_dw: Conv depthwise 120->120, 14x14->14x14 | 128 | 1.505e+08 | 2.410e+07 | 6.2 | память |
| blocks.3.0.conv_dw: Conv depthwise 120->120, 14x14->14x14 | 512 | 6.021e+08 | 9.635e+07 | 6.2 | память |
| conv_head: Conv 1x1 576->1024, 1x1->1x1 | 4 | 4.719e+06 | 2.385e+06 | 2.0 | память |
| conv_head: Conv 1x1 576->1024, 1x1->1x1 | 32 | 3.775e+07 | 2.564e+06 | 14.7 | память |
| conv_head: Conv 1x1 576->1024, 1x1->1x1 | 128 | 1.510e+08 | 3.178e+06 | 47.5 | память |
| conv_head: Conv 1x1 576->1024, 1x1->1x1 | 512 | 6.040e+08 | 5.636e+06 | 107.2 | вычисления |
| bn1 (BatchNorm+Hardswish после stem, 16x112x112): fused ~7 FLOP/элемент | 4 | 5.620e+06 | 6.423e+06 | 0.9 | память |
| bn1 (BatchNorm+Hardswish после stem, 16x112x112): fused ~7 FLOP/элемент | 32 | 4.496e+07 | 5.138e+07 | 0.9 | память |
| bn1 (BatchNorm+Hardswish после stem, 16x112x112): fused ~7 FLOP/элемент | 128 | 1.798e+08 | 2.055e+08 | 0.9 | память |
| bn1 (BatchNorm+Hardswish после stem, 16x112x112): fused ~7 FLOP/элемент | 512 | 7.193e+08 | 8.221e+08 | 0.9 | память |

Слои с большими картами признаков от батча почти не зависят, их интенсивность 7.7, 6.5 и 0.9, всегда упираются в память. У последней свёртки веса читаются один раз на весь батч, поэтому интенсивность растёт 2.0, 14.7, 47.5, 107.2. Порог 52 она проходит только на батче 512

## Triton
В репозитории моделей три папки, предобработка, энкодер и ансамбль. Энкодер на CPU. Предобработка по правилам timm, короткая сторона 256, обрезка по центру 224, нормализация ImageNet. Ансамбль принимает base64 строку, до 4 картинок в запросе. Готовность ансамбля 200

Скрипт проверки сравнивает ответ Triton с локальной предобработкой и ONNX Runtime. Проверяет 15 случаев. Картинки разного размера и формата, батч из четырёх, пять плохих входов и плохая картинка в батче, живой ли сервис после ошибок. Ошибка на всех ответах 0.00e+00
```
ALL OK
```
Если ответ расходится скрипт падает, проверил сдвинув нормализацию

## Нагрузка
Устройство CPU, 8 ядер. По одной картинке в запросе. Каждый вариант прогнал три раза, в таблице медианы

Сначала замерил с одним экземпляром предобработки. При 4 запросах очередь перед ней была 15 мс, поэтому сделал 2 экземпляра

| Запросов одновремено | Экземпляров предобработки | Объектов в секунду | p95, мс |
|---:|---:|---:|---:|
| 1 | 1 | 133.0 | 8.74 |
| 4 | 1 | 162.6 | 32.60 |
| 1 | 2 | 119.7 | 11.22 |
| 4 | 2 | 197.7 | 29.72 |

С 1 до 4 запросов сервис обрабатывает больше, 197.7 вместо 119.7 в секунду, но каждый клиент ждёт дольше, p95 вырос с 11.2 до 29.7 мс. Второй экземпляр поднял пропускную способность при 4 запросах на 22 процента. Одному запросу стало чуть хуже, возможно процессы делят ядра. Это предположение, загрузку я не мерил

## ИИ
Использовал ИИ ассистента. Сам проверил, запустил экспорт и вычисления, поднял Triton, прогнал проверку и замеры, формулы и выводы разобрал
