# ДЗ-3. MobileNetV3 Small в ONNX и NVIDIA Triton

## 1. Экспорт и проверка чисел

Выбран энкодер `timm/mobilenetv3_small_100.lamb_in1k`. После загрузки весов удаляется линейный классификатор. Выход энкодера сохраняет исходную размерность **1024**. В ONNX вход `PIXELS` имеет форму `[B, 3, 224, 224]`, выход `EMBEDDING` — `[B, 1024]`. Оба тензора используют FP32, ось `B` динамическая. Ревизия весов на Hugging Face — `76b303ec28c466e9df37f4745dfb7aef20ab87ae`.

Команды из `homework/03-triton-onnx`:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-export.txt
export HF_HUB_CACHE="$PWD/artifacts/hub"
HF_HUB_DISABLE_XET=1 .venv/bin/hf download timm/mobilenetv3_small_100.lamb_in1k \
  model.safetensors --revision 76b303ec28c466e9df37f4745dfb7aef20ab87ae
HF_HUB_OFFLINE=1 .venv/bin/python export.py
```

Проверено на Python 3.13.5 с PyTorch 2.10.0+cpu, torchvision 0.25.0+cpu, timm 1.0.24, huggingface-hub 1.33.0, safetensors 0.8.0, ONNX 1.23.2, onnxscript 0.7.2, ONNX Runtime 1.32.0 и NumPy 2.5.5.

Экспорт использует `dynamo=True`, opset 18 и синтетический батч из двух объектов. В режиме `eval()` проверка из `check_export.py` сравнила один ONNX-файл с PyTorch на одинаковых входах при двух размерах батча. Все координаты уложились в допуски `rtol=1e-3` и `atol=1e-4`.

| Батч | Форма эмбеддинга | Максимальная абсолютная ошибка |
|---:|---|---:|
| 1 | `[1, 1024]` | `4.29e-06` |
| 4 | `[4, 1024]` | `1.63e-05` |

## 2. Оценка вычислений

Использован `ultralytics-thop==2.2.5`. Скрипт профилирования `profile_encoder.py` выполняет один прямой проход на CPU с входом `[1, 3, 224, 224]` и считает трафик для больших батчей по полученным формам.

```bash
.venv/bin/python -m pip install ultralytics-thop==2.2.5
HF_HUB_CACHE="$PWD/artifacts/hub" HF_HUB_OFFLINE=1 .venv/bin/python profile_encoder.py
```

| Операции, учтённые THOP | Счётчик THOP | Оценка FLOP |
|---|---:|---:|
| `Conv2d`, включая depthwise, pointwise и свёртки внутри squeeze-and-excitation | 55 486 400 MAC | 110 972 800 |
| Batch normalization в `BatchNormAct2d` | 5 651 072 | 5 651 072 |
| `AdaptiveAvgPool2d` | 28 800 | 28 800 |
| **Итого** | **61 166 272** | **116 652 672** |

THOP считает один MAC свёртки за единицу, поэтому удваивается только вклад `Conv2d`. В итоговую оценку не входят отдельные операции прибавления bias, активации и поэлементная арифметика вне учтённых модулей, например умножение на коэффициенты squeeze-and-excitation и остаточные сложения. Расчёт ниже учитывает bias для отдельного слоя `conv_head`. Код счётчиков THOP находится в `thop/vision/basic_hooks.py`.

### Формулы трафика и FLOP

Пусть `I` и `O` — числа элементов входа и выхода на один объект, `P` — число коэффициентов слоя. Трафик равен `4 × (B × (I + O) + P)` байт. Принимаем одно чтение входа и коэффициентов и одну запись выхода. Слои считаются по отдельности, без учёта кэша, слияния операций и дополнительных промежуточных тензоров.

- Для обычной, depthwise и pointwise-свёрток `FLOP = B × O × (2 × (C_in / groups) × K_h × K_w + δ_bias)`, где `δ_bias = 1` при наличии смещения и `0` иначе. `P = C_out × ((C_in / groups) × K_h × K_w + δ_bias)`. У `conv_stem` ядро `3×3`, `groups=1`. У `blocks.0.0.conv_dw` ядро `3×3`, `groups=16`. У `conv_head` ядро `1×1`, `groups=1`, есть смещение.
- Для `bn1` в режиме инференса считаем заранее вычисленные коэффициенты масштаба и сдвига, `P = 2 × C`. Умножение и сложение на выходной элемент дают `FLOP = 2 × B × O`. Hardswish после нормализации в эту строку не входит.
- Для глобального среднего `P = 0`, `FLOP = B × C × H × W`. На канал приходятся `H × W − 1` сложений и одно деление.

Интенсивность равна `FLOP / трафик`. По спецификации NVIDIA A10 порог Roofline равен `31,2 × 10¹² FLOP/с ÷ 600 × 10⁹ байт/с = 52 FLOP/байт`. Это сравнение с обычным FP32.

| Слой и формы без B | B | FLOP | Трафик, байт | FLOP/байт | Ограничение на A10 |
|---|---:|---:|---:|---:|---|
| `conv_stem` (3, 224, 224) → (16, 112, 112) | 4 | 43_352_064 | 5_621_440 | 7.712 | память |
| `conv_stem` (3, 224, 224) → (16, 112, 112) | 32 | 346_816_512 | 44_959_424 | 7.714 | память |
| `conv_stem` (3, 224, 224) → (16, 112, 112) | 128 | 1_387_266_048 | 179_832_512 | 7.714 | память |
| `conv_stem` (3, 224, 224) → (16, 112, 112) | 512 | 5_549_064_192 | 719_324_864 | 7.714 | память |
| `blocks.0.0.conv_dw` (16, 112, 112) → (16, 56, 56) | 4 | 3_612_672 | 4_014_656 | 0.900 | память |
| `blocks.0.0.conv_dw` (16, 112, 112) → (16, 56, 56) | 32 | 28_901_376 | 32_113_216 | 0.900 | память |
| `blocks.0.0.conv_dw` (16, 112, 112) → (16, 56, 56) | 128 | 115_605_504 | 128_451_136 | 0.900 | память |
| `blocks.0.0.conv_dw` (16, 112, 112) → (16, 56, 56) | 512 | 462_422_016 | 513_802_816 | 0.900 | память |
| `conv_head` (576, 1, 1) → (1024, 1, 1) | 4 | 4_722_688 | 2_388_992 | 1.977 | память |
| `conv_head` (576, 1, 1) → (1024, 1, 1) | 32 | 37_781_504 | 2_568_192 | 14.711 | память |
| `conv_head` (576, 1, 1) → (1024, 1, 1) | 128 | 151_126_016 | 3_182_592 | 47.485 | память |
| `conv_head` (576, 1, 1) → (1024, 1, 1) | 512 | 604_504_064 | 5_640_192 | 107.178 | вычисления |
| `bn1` (16, 112, 112) → (16, 112, 112) | 4 | 1_605_632 | 6_422_656 | 0.250 | память |
| `bn1` (16, 112, 112) → (16, 112, 112) | 32 | 12_845_056 | 51_380_352 | 0.250 | память |
| `bn1` (16, 112, 112) → (16, 112, 112) | 128 | 51_380_224 | 205_521_024 | 0.250 | память |
| `bn1` (16, 112, 112) → (16, 112, 112) | 512 | 205_520_896 | 822_083_712 | 0.250 | память |
| `global_pool.pool` (576, 7, 7) → (576, 1, 1) | 4 | 112_896 | 460_800 | 0.245 | память |
| `global_pool.pool` (576, 7, 7) → (576, 1, 1) | 32 | 903_168 | 3_686_400 | 0.245 | память |
| `global_pool.pool` (576, 7, 7) → (576, 1, 1) | 128 | 3_612_672 | 14_745_600 | 0.245 | память |
| `global_pool.pool` (576, 7, 7) → (576, 1, 1) | 512 | 14_450_688 | 58_982_400 | 0.245 | память |

У `conv_head` загрузка весов и смещений даёт фиксированные `2 363 392` байта на батч, а работа и трафик входа и выхода растут с `B`. Поэтому интенсивность увеличивается с `1.977` до `107.178` FLOP/байт. При `B=128` слой ещё ограничен памятью, а при `B=512` уже вычислениями по оценке Roofline.

## 3. Сервис в Triton

Ансамбль `ensemble` принимает исходное изображение как строку base64 в тензоре `IMAGE_B64` формы `[B, 1]`. Python-бэкенд декодирует изображение, приводит его к RGB, масштабирует короткую сторону до 256 пикселей с bicubic-интерполяцией и вырезает из центра область `224 × 224`. Далее он переводит пиксели в FP32, делит на 255, нормализует каналы с `mean=(0.485, 0.456, 0.406)` и `std=(0.229, 0.224, 0.225)`, после чего передаёт `PIXELS` формы `[B, 3, 224, 224]` в энкодер ONNX Runtime. Снаружи возвращается `EMBEDDING` формы `[B, 1024]`.

Использован Triton 2.60.0 из образа `nvcr.io/nvidia/tritonserver:25.08-py3`. Версия Pillow в контейнере и локальном окружении — 13.0.0. У Python-бэкенда и ONNX Runtime по одному экземпляру `KIND_CPU`. Максимальный батч — 4.

Из `homework/03-triton-onnx` после экспорта:

```bash
cp artifacts/model.onnx model_repository/encoder/1/model.onnx
docker compose up --build -d --wait --wait-timeout 180
curl --noproxy 127.0.0.1 -sS -o /dev/null -w 'Readiness HTTP %{http_code}\n' \
  --fail http://127.0.0.1:8510/v2/models/ensemble/ready
NO_PROXY=127.0.0.1 no_proxy=127.0.0.1 .venv/bin/python sanity_check.py
```

Контрольный JPEG `control.jpg` — синтетическое RGB-изображение размером `341 × 217`. Клиент проверки `sanity_check.py` отправляет исходный JPEG по HTTP на вход ансамбля и независимо обрабатывает тот же файл локальной конфигурацией `timm`. Локальный ONNX Runtime загружает ту же модель, что и сервер. Проверка сравнивает форму, конечность значений и близость всех координат с `rtol=1e-3` и `atol=1e-4`.

```text
Readiness HTTP 200
Triton vs ONNX Runtime: shape=(1, 1024), max_abs_error=0.00e+00
```

## 4. Сервис под нагрузкой

Замер проведён на AMD Ryzen 5 5500U (6 ядер, 12 потоков, x86-64) на CPU. Клиент Perf Analyzer из SDK Triton `25.08-py3-sdk` работал на той же машине. Для обоих режимов использованы один JPEG из `inputs.json`, батч из одного объекта, один CPU-экземпляр каждого бэкенда и один и тот же HTTP-эндпоинт. Перед замером отправлено восемь успешных прогревочных запросов. Измерительные окна — по 5 секунд. Параметры описаны в документации Perf Analyzer CLI для Triton 2.60.0.

Из `homework/03-triton-onnx` при запущенном сервере:

```bash
(
set -e
sdk_image=nvcr.io/nvidia/tritonserver:25.08-py3-sdk
docker pull "$sdk_image"
mkdir -p artifacts/benchmark

python3 - <<'PY' > artifacts/benchmark/request.json
import json
from pathlib import Path

data = json.loads(Path("inputs.json").read_text())["data"][0]["IMAGE_B64"]
print(json.dumps({
    "inputs": [{"name": "IMAGE_B64", "shape": [1, 1], "datatype": "BYTES", "data": data}],
    "outputs": [{"name": "EMBEDDING"}],
}))
PY

for request in {1..8}; do
  curl --noproxy 127.0.0.1 --silent --show-error --fail --max-time 10 --output /dev/null \
    -H 'Content-Type: application/json' --data-binary @artifacts/benchmark/request.json \
    http://127.0.0.1:8510/v2/models/ensemble/infer
done

docker run --rm --network hw03_default --user "$(id -u):$(id -g)" \
  --mount "type=bind,source=$PWD/inputs.json,target=/inputs.json,readonly" \
  --mount "type=bind,source=$PWD/artifacts/benchmark,target=/results" \
  -e NO_PROXY=triton -e no_proxy=triton \
  "$sdk_image" perf_analyzer -m ensemble -i http -u triton:8000 -b 1 \
  --input-data /inputs.json --concurrency-range 1:4:3 --percentile=95 \
  --measurement-interval=5000 --max-trials=15 -f /results/results.csv
cp artifacts/benchmark/results.csv report/results.csv
)
```

| Одновременных запросов | Пропускная способность, объектов/с | Клиентский p95, мс |
|---:|---:|---:|
| 1 | 116,170 | 9,616 |
| 4 | 199,024 | 21,657 |

Исходный вывод сохранён в `results.csv`. Задержки в CSV указаны в микросекундах. Поскольку запрос содержит один объект, `Inferences/Second` соответствует объектам в секунду.

С четырьмя запросами сервис обрабатывает на 71,3% больше объектов в секунду. Для отдельного клиента p95 увеличился в 2,25 раза. По статистике Perf Analyzer среднее ожидание в очереди Python-предобработчика выросло с 0,042 до 12,088 мс. Это объясняет основную часть роста задержки в данном запуске.
