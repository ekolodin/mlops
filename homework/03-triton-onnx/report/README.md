# ДЗ-3. MobileNetV3 Small в ONNX и Triton

Сервис принимает JPEG/PNG строкой base64 и возвращает эмбеддинг изображения размерности **1024**.

## Модель

| | |
|---|---|
| Модель | [`timm/mobilenetv3_small_100.lamb_in1k`](https://huggingface.co/timm/mobilenetv3_small_100.lamb_in1k), Apache-2.0 |
| Ревизия | `76b303ec28c466e9df37f4745dfb7aef20ab87ae`, файл `model.safetensors` |
| Эмбеддинг | признаки до классификатора: `forward_features` → global avg pool → `conv_head` 1×1 (576→1024) → Hardswish. Классификатор `Linear(1024→1000)` отброшен (`forward_head(pre_logits=True)`) |
| Размерность | **1024** (исходная, без проекций) |
| Тензоры | ансамбль `IMAGE_B64` (BYTES, [B,1]) → `preprocess` → `PIXELS` (FP32, [B,3,224,224]) → `mobilenet_onnx` → `EMBEDDING` (FP32, [B,1024]) |
| Предобработка | по `pretrained_cfg` модели: короткая сторона → 256 (bicubic), center crop 224, /255, нормировка mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225) |
| Контрольный вход | `data/cats.jpg` (512×384, из `homework/02-model-service/assets`, источник — HF documentation-images) |

## Версии

| Где | Что |
|---|---|
| Локально (Python 3.12) | torch 2.15.0+cpu, torchvision 0.29.2+cpu, timm 1.0.32, safetensors 0.8.0, huggingface-hub 2.6.0, onnx 1.23.2, onnxscript 0.7.2, onnxruntime 1.32.0, ultralytics-thop 2.2.5, pillow 13.0.0, numpy 2.5.5, tritonclient 2.75.0 — всё в `requirements.txt` |
| Сервер | `nvcr.io/nvidia/tritonserver:25.08-py3` (Triton 2.60.0, ONNX Runtime 1.23.0, Python 3.12.3, numpy 1.26.4) + pillow 13.0.0 (`Dockerfile`) |
| Нагрузка | `nvcr.io/nvidia/tritonserver:25.08-py3-sdk` (perf_analyzer) |
| ONNX | opset 18, IR 10, один файл без external data |

## Команды

Из `homework/03-triton-onnx/`:

```bash
# окружение; unsafe-best-match нужен, чтобы uv брал torch из индекса PyTorch, а остальное из PyPI
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match -r requirements.txt

# веса: export.py скачивает model.safetensors нужной ревизии в weights/ (hf_hub_download),
# экспортирует ONNX в model_repository/mobilenet_onnx/1/model.onnx и сравнивает с PyTorch при B=1 и B=4
.venv/bin/python export.py

# THOP и таблица Roofline
.venv/bin/python flops.py

# Triton
docker build -t hw3-triton:25.08 .
docker network create hw3-net
docker run -d --name triton --network hw3-net --shm-size=256m \
  -p 127.0.0.1:8000:8000 -p 127.0.0.1:8001:8001 -p 127.0.0.1:8002:8002 \
  --mount type=bind,source="$PWD/model_repository",target=/models,readonly \
  hw3-triton:25.08 tritonserver --model-repository=/models
curl -s -o /dev/null -w "%{http_code}\n" localhost:8000/v2/models/embed_image/ready

# сверка ансамбля с локальным расчётом + 10 запросов прогрева
.venv/bin/python sanity_check.py

# нагрузка (inputs.json уже в репозитории, пересоздаётся make_inputs.py)
.venv/bin/python make_inputs.py
docker run --rm --network hw3-net --user "$(id -u):$(id -g)" \
  --mount type=bind,source="$PWD",target=/work -w /work \
  nvcr.io/nvidia/tritonserver:25.08-py3-sdk \
  perf_analyzer -m embed_image -i http -u triton:8000 -b 1 \
  --input-data inputs.json --concurrency-range 1:4:3 --percentile=95 -f report/results.csv

docker rm -f triton
```

## 1. Экспорт и проверка чисел

`export.py`: модель в `eval()`, обёртка `Embedder(torch.nn.Module)`, синтетический батч B=2, `torch.onnx.export(dynamo=True)` с `dynamic_shapes={"pixels": {0: Dim("batch", min=1)}}`. Сравнение PyTorch и одного и того же `model.onnx` на одинаковых входах (`standard_normal`, seed 0) через `check_export`:

```text
ONNX: opset 18, IR 10
  вход PIXELS: ['batch', 3, 224, 224]
  выход EMBEDDING: ['batch', 1024]
B=1: выход (1, 1024), максимальная абсолютная ошибка: 4.65e-06
B=4: выход (4, 1024), максимальная абсолютная ошибка: 1.03e-05
```

| B | Максимальная абсолютная ошибка |
|---:|---:|
| 1 | 4.65e-06 |
| 4 | 1.03e-05 |

## 2. Оценка вычислений

### THOP, B=1

Вход `[1, 3, 224, 224]` FP32.

```text
THOP, вход [1, 3, 224, 224]: 61.17 M ops, параметров 2.543 M
  Conv2d: 48.03 M
  Conv2d depthwise: 7.46 M
  BatchNormAct2d: 5.65 M
  AdaptiveAvgPool2d: 0.03 M
Свёртки + Linear: 55.49 M MAC = 111.0 M FLOP
```

Что учёл счётчик:

- **Conv2d** (обычные, pointwise, depthwise, свёртки SE-блоков и `conv_head`): MAC = C_out·H_out·W_out·(C_in/g)·k² на объект, без сложения bias. Итого 55.49 M MAC. Ручной подсчёт по формам слоёв даёт то же число.
- **BatchNormAct2d**: 2·numel выхода (умножение и сдвиг), 5.65 M. При инференсе BN обычно сливается со свёрткой.
- **AdaptiveAvgPool2d** (global pool): 0.03 M.
- **Не учтены** (у THOP нет правила или это функциональные вызовы): Hardswish, Hardsigmoid, ReLU, усреднение и умножение-гейт в Squeeze-Excite, residual-сложения, Flatten. Классификатор `Linear` не вызывается (`pre_logits`).

**Оценка энкодера: 2 × 55.49 M MAC ≈ 111 M FLOP на изображение** (свёртки, один MAC = два FLOP). Общие 61.17 M у THOP смешивают MAC свёрток с поэлементными операциями BN, поэтому для FLOP берём только свёртки.

### Roofline

Свёртка с группами g и ядром k×k, FP32 (4 байта):

- FLOP = 2 · B · C_out · H_out · W_out · (C_in / g) · k²
- Трафик = 4 · (B·C_in·H_in·W_in + C_out·(C_in/g)·k² + bias + B·C_out·H_out·W_out): одно чтение входа и весов, одна запись выхода.
- Частные случаи: depthwise g = C_in = C_out; pointwise k = 1; `conv_head` на карте 1×1 — это GEMM [B,576]×[576,1024]: FLOP = 2·B·576·1024, трафик = 4·(B·576 + 576·1024 + 1024 + B·1024).
- Учтены только вход, веса (+bias) и выход слоя. BN и активация считаются слитыми со свёрткой, кэш не учитывается.

Порог A10: FP32 без Tensor Cores 31.2 TFLOP/s, память 600 GB/s → **31.2e12 / 600e9 = 52 FLOP/байт**. Ниже порога ограничивает память, выше — вычисления.

| Слой и формы | B | FLOP | Трафик, байт | FLOP/байт | Ограничение на A10 |
|---|---:|---:|---:|---:|---|
| обычная свёртка 3×3: `conv_stem`, [B,3,224,224] → [B,16,112,112], k=3, s=2, g=1 | 4 | 4.335e+07 | 5.621e+06 | 7.7 | память |
| ″ | 32 | 3.468e+08 | 4.496e+07 | 7.7 | память |
| ″ | 128 | 1.387e+09 | 1.798e+08 | 7.7 | память |
| ″ | 512 | 5.549e+09 | 7.193e+08 | 7.7 | память |
| depthwise 5×5: `blocks.2.1.conv_dw`, [B,240,14,14] → [B,240,14,14], k=5, s=1, g=240 | 4 | 9.408e+06 | 1.529e+06 | 6.2 | память |
| ″ | 32 | 7.526e+07 | 1.207e+07 | 6.2 | память |
| ″ | 128 | 3.011e+08 | 4.819e+07 | 6.2 | память |
| ″ | 512 | 1.204e+09 | 1.927e+08 | 6.2 | память |
| pointwise 1×1: `blocks.4.1.conv_pw`, [B,96,7,7] → [B,576,7,7], k=1, s=1, g=1 | 4 | 2.168e+07 | 7.480e+05 | 29.0 | память |
| ″ | 32 | 1.734e+08 | 4.436e+06 | 39.1 | память |
| ″ | 128 | 6.936e+08 | 1.708e+07 | 40.6 | память |
| ″ | 512 | 2.775e+09 | 6.766e+07 | 41.0 | память |
| conv_head 1×1 на 1×1 (= GEMM): `conv_head`, [B,576,1,1] → [B,1024,1,1], k=1, s=1, g=1 | 4 | 4.719e+06 | 2.389e+06 | 2.0 | память |
| ″ | 32 | 3.775e+07 | 2.568e+06 | 14.7 | память |
| ″ | 128 | 1.510e+08 | 3.183e+06 | 47.4 | память |
| ″ | 512 | 6.040e+08 | 5.640e+06 | 107.1 | вычисления |

**Влияние батча на `conv_head`.** Веса 576·1024 занимают 2.36 МБ и читаются один раз на батч, а FLOP растут пропорционально B. При B=4 почти весь трафик — это веса, и на байт приходится 2 FLOP: слой упирается в память. С ростом B вес делится на большее число объектов, интенсивность растёт (14.7 → 47.4 → 107) и стремится к пределу 2·576·1024 / (4·(576+1024)) ≈ 184. Порог 52 пересекается при 846 848·B ≥ 122 896 384, то есть **B ≥ 146**. При B=512 слой ограничен вычислениями.

Остальные слои:

- `conv_stem` и depthwise: веса крошечные (1.7 и 24 КБ), трафик и FLOP оба пропорциональны B, поэтому интенсивность постоянна (7.7 и 6.2). У depthwise на каждый выход приходится всего k² = 25 MAC, предел 2·25/8 ≈ 6.25. Батч не помогает, эти слои всегда ограничены памятью.
- pointwise 96→576 на 7×7: при малом B заметны веса (221 КБ), дальше интенсивность выходит на предел C_in·C_out / (2·(C_in+C_out)) = 41.1. Это ниже 52, поэтому слой ограничен памятью при любом батче.

## 3. Сервис в Triton

```
model_repository/
├── preprocess/       python: IMAGE_B64 (TYPE_STRING [1]) → PIXELS (TYPE_FP32 [3,224,224]); model.py + image_transforms.py
├── mobilenet_onnx/   onnxruntime, KIND_CPU: PIXELS → EMBEDDING (TYPE_FP32 [1024]); 1/model.onnx создаёт export.py
└── embed_image/      ensemble: IMAGE_B64 → preprocess → mobilenet_onnx → EMBEDDING; 1/.gitkeep
```

Все модели: `max_batch_size: 8`, по одному экземпляру `KIND_CPU`; у энкодера включён `dynamic_batching`. Pillow добавлен в образ (`Dockerfile`) той же версии, что локально, чтобы resize давал те же пиксели.

Готовность:

```text
$ docker logs triton
| embed_image    | 1       | READY  |
| mobilenet_onnx | 1       | READY  |
| preprocess     | 1       | READY  |
$ curl -s -o /dev/null -w "%{http_code}\n" localhost:8000/v2/models/embed_image/ready
200
```

`sanity_check.py` сверяет три вещи:

1. Свою предобработку с eval-трансформом timm для этой модели.
2. Ответ ансамбля с локальной предобработкой и ONNX Runtime на том же `model.onnx`. Проверяются форма `(1, 1024)` и `allclose(rtol=1e-3, atol=1e-4)`. При расхождении скрипт завершается через `sys.exit("FAIL: ...")` с кодом 1.
3. После этого отправляет запросы прогрева.

```text
$ .venv/bin/python sanity_check.py
Предобработка против timm: максимальная абсолютная ошибка 0.00e+00
Triton: (1, 1024), локально: (1, 1024)
Triton против локального ONNX Runtime: максимальная абсолютная ошибка 0.00e+00
OK: ансамбль совпадает с локальным расчётом; прогрев 10 запросами
```

Проверка действительно ловит расхождение. Ответ Triton на `cats.jpg` против локального расчёта на `bee.jpg` даёт ошибку 4.27 и `allclose = False`. Неверный base64 сервис отклоняет с HTTP 400: `invalid image: Only base64 data is allowed`.

## 4. Сервис под нагрузкой

`inputs.json`: содержимое `data/cats.jpg` строкой base64 (95 044 символа), один объект в запросе. Перед замером сервис прогрет запросами из `sanity_check.py`.

**Устройство:** CPU Intel Core i5-1240P (12 ядер, 16 потоков), 16 ГБ RAM, ноутбук. Triton 25.08 в Docker без GPU, perf_analyzer в SDK-контейнере на той же машине (сеть `hw3-net`). Данные, экземпляры моделей и настройки сервера одинаковы в обоих опытах.

CSV: [`results.csv`](results.csv)

```text
Concurrency,Inferences/Second,Client Send,Network+Server Send/Recv,Server Queue,Server Compute Input,Server Compute Infer,Server Compute Output,Client Recv,p50 latency,p90 latency,p95 latency,p99 latency
1,120.939,85,400,1,43,7577,101,0,8344,8659,8833,9757
4,171.241,84,15678,1,46,7391,99,0,23125,25663,26057,27182
```

| Режим | Пропускная способность, объектов/с | p50, мс | p95, мс |
|---|---:|---:|---:|
| 1 запрос в работе | 120.9 | 8.34 | **8.83** |
| 4 запроса в работе | 171.2 | 23.13 | **26.06** |

Разбивка сервера из вывода perf_analyzer (средние, мс):

| Режим | preprocess: очередь | preprocess: вычисление | mobilenet_onnx: очередь | mobilenet_onnx: вычисление |
|---|---:|---:|---:|---:|
| 1 | 0.04 | 5.91 | 0.05 | 1.67 |
| 4 | 15.31 | 5.70 | 0.06 | 1.69 |

**Что изменилось.**

- **Для одного клиента** стало хуже: p95 вырос в 3 раза, с 8.8 до 26.1 мс. Вычисления не замедлились (≈5.8 мс предобработка + 1.7 мс энкодер). Вся прибавка — это ожидание в очереди `preprocess` (15.3 мс): у Python-модели один экземпляр, и каждый запрос стоит за тремя другими.
- **Для сервиса в целом** стало лучше: пропускная способность выросла на 42%, с 120.9 до 171.2 объектов/с. При одном клиенте сервер простаивает, пока ответ идёт к клиенту и приходит следующий запрос, а энкодер ждёт предобработку. При четырёх запросах в работе очередь не пустеет, и предобработка следующего запроса идёт, пока энкодер считает предыдущий.
- **Потолок** задаёт `preprocess`: 1 / 5.8 мс ≈ 172 объекта/с, получено 171. Проверка по закону Литтла: 4 / 23.3 мс ≈ 172 объекта/с.
- Энкодер загружен меньше чем на треть. Число исполнений равно числу запросов (3097), то есть dynamic batching ничего не склеил: запросы выходят из однопоточной предобработки по одному.
- Чтобы поднять пропускную способность, нужно ускорить узкое место: дать `preprocess` несколько экземпляров (`count: 2–4`) или ускорить декодирование JPEG и resize.

## Использование ИИ

Код (`export.py`, `flops.py`, `sanity_check.py`, `make_inputs.py`, `model_repository/`, `Dockerfile`) и отчёт написаны с помощью Claude (Claude Code). Сам проверил, выполнив у себя все команды из раздела «Команды»:
- `export.py`: ONNX с динамической осью батча `PIXELS ['batch', 3, 224, 224] → EMBEDDING ['batch', 1024]`, ошибки при B=1 и B=4 совпали с отчётом (4.65e-06 и 1.03e-05);
- `flops.py`: 55.49 M MAC (111 M FLOP) по THOP и таблица Roofline совпали с отчётом;
- собрал образ и запустил Triton: `/v2/models/embed_image/ready` вернул 200;
- `sanity_check.py`: предобработка совпадает с timm, ответ ансамбля — с локальным ONNX Runtime (ошибка 0), итог `OK`;
- `perf_analyzer`: замеры в разделе 4 и `results.csv` получены в моём прогоне.
