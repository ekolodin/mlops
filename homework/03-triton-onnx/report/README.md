# ДЗ-3: MobileNetV3 Small → ONNX → Triton (CPU)

Выбрана модель изображений **timm/mobilenetv3_small_100.lamb_in1k**, ревизия HF `76b303ec28c466e9df37f4745dfb7aef20ab87ae`.
Эмбеддинг — признаки до классификатора (`num_classes=0`): **D = 1024** (после global pool и conv_head).
Устройство: **CPU**, GPU на машине нет (A10 используется только в теоретической части).
Окружение: x86_64 (Intel Xeon, 8 vCPU, 1 поток на ядро), **ОЗУ 15 ГиБ**, Linux, Docker; на хосте параллельно запущены посторонние контейнеры (Jenkins/Nexus/SonarQube и др.), поэтому замеры нагрузки повторялись по 3 раза (см. раздел 4).

## Версии
Python 3.13.5, torch 2.15.0+cpu, timm 1.0.32, onnx 1.23.2, onnxscript 0.7.2, onnxruntime 1.32.0, ultralytics-thop 2.2.5, tritonclient 2.75.0, numpy 2.5.4, Pillow 13.0.0 (локально);
в Triton-образе `nvcr.io/nvidia/tritonserver:25.08-py3` + Pillow 11.3.0; perf_analyzer из `nvcr.io/nvidia/tritonserver:25.08-py3-sdk`.

## Команды (из каталога `homework/03-triton-onnx/`)
```bash
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install timm onnx onnxscript onnxruntime ultralytics-thop numpy pillow "tritonclient[http]" huggingface_hub

# 1. Получение весов (внутри export.py, по зафиксированной ревизии) + экспорт + сравнение PyTorch/ONNX
.venv/bin/python export.py          # -> model_repository/encoder/1/model.onnx (+ model.onnx.data)
# 2. FLOP/roofline
.venv/bin/python flops.py
# 3. Triton
docker build -t hw3-triton .
docker network create hw3-network
docker run -d --name hw3-triton --network hw3-network --shm-size=1g -p 127.0.0.1:8000:8000 \
  -v $PWD/model_repository:/models:ro hw3-triton tritonserver --model-repository=/models --disable-auto-complete-config
curl -f localhost:8000/v2/models/ensemble/ready
.venv/bin/python sanity_check.py --url localhost:8000     # (или TRITON_URL=...), 15 автоматических проверок
.venv/bin/python check_preprocess.py                       # предобработка против transforms из timm
# 4. Нагрузка (inputs/inputs.json — base64 inputs/cats.jpg, формат perf_analyzer)
docker run --rm --network hw3-network -v $PWD:/work -w /work nvcr.io/nvidia/tritonserver:25.08-py3-sdk \
  perf_analyzer -m ensemble -i http -u hw3-triton:8000 -b 1 --input-data inputs/inputs.json \
  --concurrency-range 1:4:3 --percentile=95 --measurement-interval 10000 --stability-percentage 20 -f report/results.csv
# сравнение instance_group count 1 vs 2 (3 повтора каждого): bash perf_compare.sh
```

## 1. Экспорт и проверка чисел
`export.py`: обёртка `Encoder` (timm, `eval()`, `num_classes=0`), `torch.onnx.export(..., dynamo=True, opset_version=18, input_names=["PIXELS"], output_names=["EMBEDDING"], dynamic_shapes={"pixels": {0: Dim("batch")}})`, синтетический батч из 2 объектов.
Вес ONNX лежит во внешнем файле `model.onnx.data` (в Git не добавляется; Triton читает его из того же каталога).
Одинаковые входы подаются в PyTorch и в **тот же файл ONNX** (`check_export`):

```
saved model_repository/encoder/1/model.onnx 309435 bytes
ONNX inputs: [('PIXELS', ['batch', 3, 224, 224])]
ONNX outputs: [('EMBEDDING', ['batch', 1024])]
B=1: форма эмбеддинга (1, 1024), максимальная абсолютная ошибка: 1.17e-05
B=4: форма эмбеддинга (4, 1024), максимальная абсолютная ошибка: 1.60e-05
```

| Батч | Максимальная абсолютная ошибка |
|---|---|
| B=1 | 1.17e-05 |
| B=4 | 1.60e-05 |

## 2. Оценка вычислений
Вывод THOP (вход `[1,3,224,224]`):
```
THOP: вход (1, 3, 224, 224), сумма ops=61,166,272, параметров=1,517,856
THOP по типам модулей (MACs для Conv/Linear, 'ops' для BN/пулинга; активации THOP считает нулём):
  Conv2d                 count= 53 ops=55,486,400
  BatchNormAct2d         count= 34 ops=5,651,072
  AdaptiveAvgPool2d      count=  1 ops=28,800
FLOP = 2*Conv/Linear + прочие ops = 116,652,672 (MAC=55,486,400, прочие=5,679,872)

```
THOP учёл: Conv2d (MAC), BatchNormAct2d, AdaptiveAvgPool2d. Активации (Hardswish, ReLU, Hardsigmoid) THOP считает нулём; SE-блоки учтены как обычные Conv2d.
Один MAC — умножение с накоплением, то есть 2 FLOP. Так переводятся только свёртки и линейные слои. У BatchNorm и пулинга в выдаче THOP нет MAC: там отдельные ops, их удваивать нельзя.
Свёртки: 2 × 55 486 400 = 110 972 800 FLOP. BN и пулинг: 5 651 072 + 28 800 = 5 679 872 FLOP. Энкодер при B=1: **116 652 672 FLOP (116.65 MFLOP)**.

**Формулы** (FP32, 4 байта на элемент, одно чтение входа и весов, одна запись выхода, без кэша):
- Conv: `FLOP = 2·B·Hout·Wout·Cout·(Cin/groups)·k²`; `байт = 4·(B·Cin·Hin·Win + Cout·(Cin/groups)·k² + B·Cout·Hout·Wout)` (depthwise: groups = Cin).
- Поэлементный слой BN+Hardswish (fused): `FLOP ≈ 7·N`, `байт = 4·2·N`, `N = B·C·H·W` (читаем и пишем тензор; параметры BN пренебрежимо малы).
- Блока трансформера в этой модели нет (MobileNetV3 — свёрточная сеть).

**Порог A10** (datasheet): FP32 31.2 TFLOPS (без Tensor Cores) / 600 GB/s = **52 FLOP/байт**. Ниже — упираемся в память, выше — в вычисления.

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

**Влияние размера батча.** Для свёрток с большими картами признаков (stem, pointwise, depthwise) FLOP и трафик активаций растут линейно с B, а веса маленькие — интенсивность от B почти не зависит (7.7, 6.5, 0.9 FLOP/байт) и слой всегда memory-bound. Для `conv_head` (576→1024 на карте 1×1, фактически матричное умножение) веса (2.36 МБ) читаются один раз на весь батч, поэтому при росте B интенсивность растёт: 2.0 → 14.7 → 47.5 → 107.2 FLOP/байт, и только при B=512 слой пересекает порог 52 и становится compute-bound. Вывод: большой батч помогает за счёт амортизации чтения весов, но почти вся сеть (depthwise, BN, активации) остаётся memory-bound.

## 3. Сервис в Triton
`model_repository/`: `preprocess` (python backend), `encoder` (onnxruntime, `KIND_CPU`, max_batch_size 4), `ensemble` (вход `IMAGE_B64` — строка base64, выход `EMBEDDING` [B,1024]; в `1/` лежит `.gitkeep`).
- **Батч.** `max_batch_size: 4` у `preprocess`, `encoder` и `ensemble` разрешает клиенту отправить до четырёх картинок одним запросом (`sanity_check.py`, B=4). Блока `dynamic_batching {}` нет: Triton не объединяет независимые запросы сам. `instance_group count` — это число параллельных экземпляров предобработки, а не размер батча.
- **Предобработка** (`preprocess/1/preprocessing.py`, чистая функция, её же импортирует `sanity_check.py`): `verify()` файла (ловит PNG с битой CRC), конвертация в RGB (серые/RGBA ок), resize короткой стороны до 256 bicubic (длинная — `int(256·long/short)`, как torchvision), center crop 224, нормализация ImageNet. Независимая проверка против `timm.data.create_transform` для картинок разных размеров/режимов (`check_preprocess.py`):
```
timm config: {'input_size': (3, 224, 224), 'interpolation': 'bicubic', 'crop_pct': 0.875, 'mean': (0.485, 0.456, 0.406), 'std': (0.229, 0.224, 0.225)}
cats.jpg (реальный JPEG): форма (1, 3, 224, 224), макс. абс. разница с timm 0.00e+00
широкий 400x150 JPEG: форма (1, 3, 224, 224), макс. абс. разница с timm 0.00e+00
высокий 150x400 JPEG: форма (1, 3, 224, 224), макс. абс. разница с timm 0.00e+00
квадрат 64x64 PNG (апскейл): форма (1, 3, 224, 224), макс. абс. разница с timm 0.00e+00
серый 300x200 PNG (режим L): форма (1, 3, 224, 224), макс. абс. разница с timm 0.00e+00
RGBA 220x330 PNG: форма (1, 3, 224, 224), макс. абс. разница с timm 0.00e+00
OK: предобработка совпадает с timm
```
- **Ошибки клиента.** Python-бэкенд ловит `ValueError, OSError, SyntaxError, DecompressionBombError` (плохой base64, не-ASCII, не картинка, обрезанный JPEG, PNG с битой CRC — Pillow бросает `SyntaxError`) и возвращает ответ с ошибкой; процесс не падает.
- `/v2/models/ensemble/ready` → HTTP 200; лог загрузки (финальная конфигурация, `preprocess` count=2):
```
I1215 19:30:05.304956 1 model_lifecycle.cc:849] "successfully loaded 'encoder'"
I1215 19:30:05.458174 1 model_lifecycle.cc:849] "successfully loaded 'preprocess'"
I1215 19:30:05.458504 1 model_lifecycle.cc:849] "successfully loaded 'ensemble'"
```
- `sanity_check.py [--url localhost:8000 | TRITON_URL] [--model ensemble]` — 15 автоматических проверок (при любой неудаче exit code 1):
```
Triton: 127.0.0.1:8000, модель: ensemble
OK   B=1 cats.jpg (реальный JPEG): форма (1, 1024), макс. абс. ошибка Triton vs локально 0.00e+00
OK   B=1 широкий 400x150 JPEG: форма (1, 1024), макс. абс. ошибка Triton vs локально 0.00e+00
OK   B=1 высокий 150x400 JPEG: форма (1, 1024), макс. абс. ошибка Triton vs локально 0.00e+00
OK   B=1 квадрат 64x64 PNG (апскейл): форма (1, 1024), макс. абс. ошибка Triton vs локально 0.00e+00
OK   B=1 серый 300x200 PNG (режим L): форма (1, 1024), макс. абс. ошибка Triton vs локально 0.00e+00
OK   B=1 RGBA 220x330 PNG: форма (1, 1024), макс. абс. ошибка Triton vs локально 0.00e+00
OK   B=4 один запрос: форма (4, 1024), макс. абс. ошибка Triton vs локально 0.00e+00
OK   ошибка на входе: не base64 ('%%%'): отклонён ("[500] in ensemble 'ensemble', Invalid image input: Error: Only base64 ")
OK   ошибка на входе: base64 не-ASCII ('я'): отклонён ("[500] in ensemble 'ensemble', Invalid image input: Error: Only base64 ")
OK   ошибка на входе: base64 от текста, не картинка: отклонён ("[500] in ensemble 'ensemble', Invalid image input: UnidentifiedImageEr")
OK   ошибка на входе: обрезанный JPEG: отклонён ("[500] in ensemble 'ensemble', Invalid image input: OSError: image file")
OK   ошибка на входе: PNG с битой CRC: отклонён ("[500] in ensemble 'ensemble', Invalid image input: SyntaxError: broken")
OK   плохая картинка в батче B=2: запрос отклонён целиком
OK   после ошибок: ensemble ready: ready
OK   после ошибок: cats.jpg: форма (1, 1024), макс. абс. ошибка Triton vs локально 0.00e+00
ALL OK
```
Triton отдаёт ошибку python-бэкенда клиенту как HTTP 500 (`InferenceServerException`); это ответ об ошибке, а не падение: следующие проверки показывают, что сервис остаётся готов и отвечает верно. Проверка, что скрипт падает при расхождении (искусственно сдвинута нормализация в локальной предобработке), даёт exit code 1:
```
FAILED: 8 проверок: ['B=1 cats.jpg (реальный JPEG)', 'B=1 широкий 400x150 JPEG', 'B=1 высокий 150x400 JPEG', 'B=1 квадрат 64x64 PNG (апскейл)', 'B=1 серый 300x200 PNG (режим L)', 'B=1 RGBA 220x330 PNG', 'B=4 один запрос', 'после ошибок: cats.jpg']
FAIL B=1 cats.jpg (реальный JPEG): форма (1, 1024), макс. абс. ошибка Triton vs локально 5.11e-01
FAIL B=1 широкий 400x150 JPEG: форма (1, 1024), макс. абс. ошибка Triton vs локально 4.90e-01
FAIL B=1 высокий 150x400 JPEG: форма (1, 1024), макс. абс. ошибка Triton vs локально 6.65e-01
FAIL B=1 квадрат 64x64 PNG (апскейл): форма (1, 1024), макс. абс. ошибка Triton vs локально 6.61e-01
FAIL B=1 серый 300x200 PNG (режим L): форма (1, 1024), макс. абс. ошибка Triton vs локально 1.07e+00
FAIL B=1 RGBA 220x330 PNG: форма (1, 1024), макс. абс. ошибка Triton vs локально 9.51e-01
FAIL B=4 один запрос: форма (4, 1024), макс. абс. ошибка Triton vs локально 6.65e-01
FAIL после ошибок: cats.jpg: форма (1, 1024), макс. абс. ошибка Triton vs локально 5.11e-01
exit code: 1
```

## 4. Нагрузка
Устройство: CPU (8 vCPU), один объект в запросе (`-b 1`), перед замером выполнены прогревочные запросы. Из-за шума на общем хосте первый прогон с окном по умолчанию не стабилизировался, поэтому добавлено `--measurement-interval 10000 --stability-percentage 20` (одинаково для всех сравниваемых вариантов); каждый вариант измерен 3 раза, в таблице — медианы.

**Один и четыре одновременных запроса.** В каждом запросе один объект (`-b 1`). Для итоговой конфигурации (`preprocess` count=2, медиана трёх прогонов) рост concurrency с 1 до 4 поднял пропускную способность со 119.7 до 197.7 объектов/с, а клиентский p95 — с 11.2 до 29.7 мс. Сервис обрабатывает больше изображений в секунду, отдельный клиент ждёт ответ дольше.

**Два экземпляра предобработки.** Узкое место раннего прогона — python-бэкенд (JPEG-декод и resize). При C=4 медиана очереди `preprocess` по трём прогонам была 15.14 мс. Изменён только `instance_group` у `preprocess`: count 1 → **2**.

| Вариант | C=1: объектов/с | C=1: p95, мс | C=4: объектов/с | C=4: p95, мс |
|---|---:|---:|---:|---:|
| Ранний прогон (count=1, один замер, `results_before.csv`) | 123.4 | 9.72 | 153.6 | 35.14 |
| count=1 (`max_batch_size: 4`, без dynamic batching; медиана 3 прогонов) | 133.0 | 8.74 | 162.6 | 32.60 |
| **count=2 (итог; медиана 3 прогонов)** | 119.7 | 11.22 | **197.7** | **29.72** |

Медиана очереди `preprocess` при C=4: 15.14 мс → 4.77 мс. Итоговый CSV (прогон с медианной пропускной способностью) — `results.csv`, полный вывод — `perf_analyzer.txt`, все прогоны — `perf_runs/`, ранний прогон — `results_before.csv`, `perf_analyzer_before.txt`:
```
Concurrency,Inferences/Second,Client Send,Network+Server Send/Recv,Server Queue,Server Compute Input,Server Compute Infer,Server Compute Output,Client Recv,p50 latency,p90 latency,p95 latency,p99 latency
1,119.898,70,0,1,36,7661,735,0,8096,9467,11107,14283
4,197.729,78,7727,1,48,11953,374,0,19725,26988,29538,34746
```

**Вывод по экземплярам.** При четырёх одновременных запросах второй экземпляр предобработки увеличил пропускную способность примерно на 22% (162.6 → 197.7 объектов/с) и снизил p95 с 32.6 до 29.7 мс. При одном запросе пропускная способность снизилась (133.0 → 119.7), а p95 вырос с 8.7 до 11.2 мс. Возможное объяснение — конкуренция процессов за CPU: на машине 8 vCPU, и параллельно работали другие контейнеры. Замеров загрузки ядер нет, поэтому это гипотеза, а не установленная причина.

## Использование ИИ
При подготовке работы использовался ИИ-ассистент. Самостоятельно проверены `export.py` (ошибки PyTorch↔ONNX 1.17e-05 при B=1 и 1.60e-05 при B=4), перевод THOP в FLOP (116 652 672, без удвоения BN и пулинга), `check_preprocess.py`, подъём Triton (`ensemble/ready` = 200), `sanity_check.py` (15 проверок) и `perf_analyzer` для C=1 и C=4 — по три прогона для count=1 и count=2.
