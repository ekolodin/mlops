# Отчёт по ДЗ-3: Модель в ONNX и NVIDIA Triton

## Модель и окружение

- **Модель:** [timm/mobilenetv3_small_100.lamb_in1k](https://huggingface.co/timm/mobilenetv3_small_100.lamb_in1k)
- **Ревизия (commit hash):** `76b303ec28c466e9df37f4745dfb7aef20ab87ae`
- **Получение эмбеддинга:** признаки до классификатора (`num_classes=0` в `timm`), размерность эмбеддинга `D = 1024` (выход `[B, 1024]`, FP32).
- **Предобработка изображения:** декодирование JPEG из base64 → `RGB` → `resize((256, 256), BILINEAR)` → `center crop (224, 224)` → нормализация ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) → NCHW `[B, 3, 224, 224]` FP32.
- **Устройство:** CPU `AMD Ryzen 5 5600H with Radeon Graphics` (6 ядер / 12 потоков), Docker Desktop.

### Версии зависимостей

Локальное окружение (`Python 3.14.4`, см. [requirements.txt](../requirements.txt)):
- `torch==2.15.0`
- `torchvision==0.29.2`
- `timm==1.0.32`
- `onnx==1.23.2`
- `onnxscript==0.7.2`
- `onnxruntime==1.32.0`
- `thop==0.1.1.post2209072238`
- `numpy==2.5.1`
- `pillow==13.0.0`
- `tritonclient==2.75.0`

Образы Docker:
- Triton Server: `nvcr.io/nvidia/tritonserver:25.08-py3` + `Pillow==11.3.0` (см. [Dockerfile](../Dockerfile))
- Perf Analyzer SDK: `nvcr.io/nvidia/tritonserver:25.08-py3-sdk`

---

## 1. Экспорт в ONNX и проверка чисел

Веса загружаются из Hugging Face по закреплённой ревизии `76b303ec28c466e9df37f4745dfb7aef20ab87ae`, модель переводится в `eval()`. Экспорт выполняется через `torch.onnx.export(..., dynamo=True, dynamic_shapes=...)` на синтетическом батче `B=2`, тензоры названы `PIXELS -> EMBEDDING`. Далее в том же скрипте `model_repository/embedder-onnx/1/model.onnx` проверяется через `check_export.py` на `B=1` и `B=4` на идентичных входах для PyTorch и ONNX Runtime.

Команда запуска (из каталога `homework/03-triton-onnx`):
```bash
python export.py
```

Результаты проверки:

| Размер батча `B` | Форма выхода | Максимальная абсолютная ошибка |
|---:|---|---:|
| 1 | `(1, 1024)` | `3.93e-06` |
| 4 | `(4, 1024)` | `1.55e-05` |

Обе проверки `check_export` (`rtol=1e-3`, `atol=1e-4`) пройдены успешно.

---

## 2. Оценка вычислений (THOP и Roofline для NVIDIA A10)

Команда запуска:
```bash
python analyze_compute.py
```

### Оценка FLOP через THOP при `B = 1`

- **Форма входа:** `(1, 3, 224, 224)` (FP32)
- **Учтённые операции THOP:** `Conv2d` (`count_convNd`) и `AdaptiveAvgPool2d` (`count_adap_avgpool`); для `ReLU` и `Sequential` зарегистрирован `zero_ops()`, а специфические модули `timm` (`BatchNormAct2d`, `Hardswish`, `Hardsigmoid`) счётчиком не учитываются.
- **MACs:** `55,515,200`
- **FLOPs (при 1 MAC = 2 FLOP):** `111,030,400` (~111.03 MFLOP)
- **Параметры:** `1,505,744`

### Теоретический расчёт и Roofline на NVIDIA A10

По спецификации NVIDIA A10 (FP32 без Tensor Cores):
- Пиковая производительность FP32: `31.2 TFLOPS` (`31.2e12 FLOP/с`)
- Пропускная способность памяти: `600 GB/s` (`600e9 байт/с`)
- Порог арифметической интенсивности (ridge point): `31.2e12 / 600e9 = 52.0 FLOP/байт`

Ниже `52.0 FLOP/байт` слой ограничен памятью (**Память**), выше — вычислениями (**Вычисления**).

Формулы для `Conv2d` (с группами $g$, ядром $K \times K$, 4 байта на элемент FP32, одно чтение входа и весов + одна запись выхода):
- $\text{FLOP} = 2 \cdot B \cdot C_{\text{out}} \cdot H_{\text{out}} \cdot W_{\text{out}} \cdot \frac{C_{\text{in}}}{g} \cdot K^2$
- $\text{Трафик (байт)} = 4 \cdot \left(B C_{\text{in}} H_{\text{in}} W_{\text{in}} + C_{\text{out}} \frac{C_{\text{in}}}{g} K^2 + \text{bias} + B C_{\text{out}} H_{\text{out}} W_{\text{out}}\right)$
- $\text{AI} = \frac{\text{FLOP}}{\text{Трафик}}$

Для анализа выбраны три основных типа слоёв MobileNetV3 Small:
1. Обычная свёртка `Conv2d 3x3 stem` (`3 -> 16`, `224x224 -> 112x112`, `g=1`).
2. Глубинная свёртка `Depthwise Conv2d 5x5` (`288 -> 288`, `7x7 -> 7x7`, `g=288`).
3. Поточечная свёртка / полносвязный слой `Pointwise 1x1 / Linear` (`conv_head`: `576 -> 1024`, `1x1`, `g=1`, с `bias`).

| Слой и формы | B | FLOP | Трафик, байт | FLOP/байт | Ограничение на A10 |
|---|---:|---:|---:|---:|---|
| Conv2d 3x3 stem (3->16, 224->112) | 4 | 43,352,064 | 5,621,440 | 7.71 | Память |
| Conv2d 3x3 stem (3->16, 224->112) | 32 | 346,816,512 | 44,959,424 | 7.71 | Память |
| Conv2d 3x3 stem (3->16, 224->112) | 128 | 1,387,266,048 | 179,832,512 | 7.71 | Память |
| Conv2d 3x3 stem (3->16, 224->112) | 512 | 5,549,064,192 | 719,324,864 | 7.71 | Память |
| Depthwise Conv2d 5x5 (288->288, 7x7) | 4 | 2,822,400 | 480,384 | 5.88 | Память |
| Depthwise Conv2d 5x5 (288->288, 7x7) | 32 | 22,579,200 | 3,641,472 | 6.20 | Память |
| Depthwise Conv2d 5x5 (288->288, 7x7) | 128 | 90,316,800 | 14,479,488 | 6.24 | Память |
| Depthwise Conv2d 5x5 (288->288, 7x7) | 512 | 361,267,200 | 57,831,552 | 6.25 | Память |
| Pointwise 1x1 / Linear (576->1024, 1x1) | 4 | 4,718,592 | 2,388,992 | 1.98 | Память |
| Pointwise 1x1 / Linear (576->1024, 1x1) | 32 | 37,748,736 | 2,568,192 | 14.70 | Память |
| Pointwise 1x1 / Linear (576->1024, 1x1) | 128 | 150,994,944 | 3,182,592 | 47.44 | Память |
| Pointwise 1x1 / Linear (576->1024, 1x1) | 512 | 603,979,776 | 5,640,192 | 107.08 | Вычисления |

### Влияние размера батча (на примере `Pointwise 1x1 / Linear 576->1024`)

Объём весов этого слоя фиксирован (`576 × 1024 + 1024 = 590,848` параметров ≈ `2.36 МБ`) и не зависит от `B`, тогда как объём вычислений (`FLOP`) и трафик активаций растут линейно с `B`. При `B = 4` почти весь трафик памяти приходится на чтение весов (`2.36 МБ` из `2.39 МБ`), поэтому интенсивность составляет всего `1.98 FLOP/байт` (глубоко в области memory-bound). При увеличении батча веса переиспользуются на большем числе объектов: на `B = 32` интенсивность вырастает до `14.70`, на `B = 128` — до `47.44` (почти у порога A10 `52.0`), а при `B = 512` достигает `107.08 FLOP/байт`, и слой переходит из режима ограничения по памяти в режим ограничения по вычислениям (compute-bound). При дальнейшем росте `B` интенсивность стремится к пределу $\frac{2 \cdot 576 \cdot 1024}{4 \cdot (576 + 1024)} = 184.32\text{ FLOP/байт}$, где доминирует уже трафик активаций.

---

## 3. Сервис в NVIDIA Triton

Структура `model_repository/`:
- `image-processor/` — Python-бэкенд (`KIND_CPU`, `count: 1`), принимает `IMAGE_B64` (`TYPE_STRING`), отдаёт `PIXELS` (`TYPE_FP32`, `[3, 224, 224]`).
- `embedder-onnx/` — ONNX Runtime (`KIND_CPU`, `count: 1`), принимает `PIXELS`, отдаёт `EMBEDDING` (`TYPE_FP32`, `[1024]`).
- `ensemble/` — ансамбль (`platform: "ensemble"`, пустой каталог `1/.gitkeep`), связывает `image-processor` → `embedder-onnx`.

### Сборка, запуск и проверка готовности

```bash
docker compose build
docker compose up -d --wait
curl -i http://localhost:8000/v2/models/ensemble/ready
```

Ответ сервера:
```text
HTTP/1.1 200 OK
Content-Length: 0
Content-Type: text/plain
```

### Проверка `sanity_check.py`

```bash
python sanity_check.py
```

Результат (контрольный вход [sample.jpg](../sample.jpg)):
```text
OK | shape=(1, 1024) | max_abs_diff=0.00e+00
```

Ответ ансамбля Triton по форме и значениям полностью совпадает с локальной предобработкой и ONNX Runtime.

---

## 4. Сервис под нагрузкой (`perf_analyzer`)

### Подготовка `inputs.json` и прогрев

Файл [inputs.json](../inputs.json) содержит base64-строку изображения [sample.jpg](../sample.jpg) для входа `IMAGE_B64`:
```bash
python -c "import base64, json; from pathlib import Path; b64 = base64.b64encode(Path('sample.jpg').read_bytes()).decode('utf-8'); Path('inputs.json').write_text(json.dumps({'data': [{'IMAGE_B64': [b64]}]}), encoding='utf-8')"
```

Прогрев сервиса (5 последовательных запросов):
```bash
for i in 1 2 3 4 5; do python sanity_check.py; done
```

### Нагрузочный тест

Запуск `perf_analyzer` из SDK-образа в сети Docker-сервиса `03-triton-onnx_default` (один объект на запрос `-b 1`, одинаковые настройки сервера и число инстансов для обоих режимов; для стабильного схождения на CPU в Docker Desktop заданы `--measurement-interval 10000 --stability-percentage 20`):

```bash
docker run --rm \
  --network 03-triton-onnx_default \
  -v "$PWD:/work" -w /work \
  nvcr.io/nvidia/tritonserver:25.08-py3-sdk \
  perf_analyzer -m ensemble -i http -u triton:8000 -b 1 \
  --input-data inputs.json --concurrency-range 1:4:3 --percentile=95 \
  --measurement-interval 10000 --stability-percentage 20 -f results.csv
```

Остановка сервиса после замеров:
```bash
docker compose down
```

### Результаты ([results.csv](../results.csv))

Устройство: CPU `AMD Ryzen 5 5600H` (6 ядер / 12 потоков), `KIND_CPU`, по 1 экземпляру `image-processor` и `embedder-onnx`.

| Concurrency | Пропускная способность, объектов/с | Клиентский p95, мс | Средняя очередь на сервере (из лога), мс |
|---:|---:|---:|---:|
| 1 | `88.15` | `14.63` (`14634 usec`) | `0.19` (`193 usec`) |
| 4 | `122.54` | `46.68` (`46677 usec`) | `18.74` (`18737 usec`) |

### Выводы по замерам

- **Для сервиса в целом:** при росте числа одновременных клиентов с `1` до `4` пропускная способность выросла на **+39.0%** (с `88.15` до `122.54` объектов/с). Несмотря на `count: 1` у каждой модели, ансамбль работает конвейерно: пока `embedder-onnx` выполняет инференс одного запроса (`~3.9 мс`), Python-бэкенд `image-processor` уже декодирует и ресайзит следующий запрос (`~7.3 мс`), за счёт чего CPU утилизируется плотнее. Дальнейший рост упирается в один экземпляр `image-processor` (самый медленный этап пайплайна).
- **Для одного клиента:** клиентский `p95` вырос в **3.19 раза** (с `14.63` до `46.68` мс). Причина видна в серверной разбивке `perf_analyzer`: время ожидания в очереди выросло почти в 100 раз — с `0.19 мс` до `18.74 мс` (из них `16.21 мс` приходится на очередь в `image-processor` и `2.53 мс` — на `embedder-onnx`), так как 4 одновременных запроса конкурируют за один экземпляр обработчика.

---

## Использование ИИ

Для генерации шаблонов скриптов (`export.py`, `analyze_compute.py`, `model.py`, `sanity_check.py`), конфигураций `config.pbtxt` и оформления отчёта использовался ИИ-ассистент. Самостоятельно проверены: корректность ревизии модели на Hugging Face, выполнение экспорта ONNX и прохождение `check_export` для `B=1` и `B=4`, формулы и числа Roofline для NVIDIA A10, сборка и запуск Docker-контейнера Triton, ответ `/v2/models/ensemble/ready`, совпадение выходов в `sanity_check.py` (`max_abs_diff=0.00e+00`) и реальные замеры `perf_analyzer` в `results.csv`.
