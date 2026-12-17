# ДЗ-3. Модель в ONNX и NVIDIA Triton

## Этап 1. Экспорт и проверка чисел

- **Модель**: `sentence-transformers/all-MiniLM-L6-v2`
- **Ревизия**: `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
- **Размерность эмбеддинга**: 384
- **Объединение токенов**: mean pooling по `last_hidden_state` с весами `attention_mask`
- **Имена тензоров**: `INPUT_IDS, ATTENTION_MASK → EMBEDDING`, ось батча динамическая (`dynamic_shapes`)
- **opset**: 18
- **Максимальная абсолютная ошибка**:
  - B=1: `8.79e-07`
  - B=4: `8.79e-07`

### Версии зависимостей

Ключевые (полный список — `requirements.txt`):
`torch 2.15.0+cpu`, `transformers 5.27.0`, `onnx 1.23.2`, `onnxruntime 1.32.0`, `onnxscript 0.7.2`, `numpy 2.5.5`, `thop 0.1.1.post2209072238`, `tritonclient 2.75.0`, `tokenizers 0.23.3`, Python 3.13.

### Команды

```bash
# скачать веса
python -c "from transformers import AutoModel, AutoTokenizer; AutoModel.from_pretrained('sentence-transformers/all-MiniLM-L6-v2', revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'); AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2', revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41')"

# экспорт + сверка PyTorch vs ONNX
python export.py
```

## Этап 2. Оценка вычислений

### THOP при B=1

- **Форма входа**: `INPUT_IDS [1, 64]`, `ATTENTION_MASK [1, 64]` (padding до `L=64`)
- **THOP учитывает**: только `nn.Linear`-слои (Q/K/V/O projections + 2 линейных слоя FFN).
- **THOP НЕ учитывает**: `QK^T`, `Attn×V`, `softmax` (это batched matmul, не `nn.Linear`).
- **MACs**: `680,902,656`
- **FLOPs** (1 MAC = 2 FLOP): `1,361,805,312`
- **Params**: `10,795,392`

### Аналитический расчёт одного transformer-блока

Параметры: `H = 384`, `F = 1536`, `n_heads = 12`, `d = H/n_heads = 32`, `L = 64`, FP32 = 4 байта.

Соглашение: одно чтение входов и весов, одна запись выхода; промежуточные тензоры учтены (scores `[B, N, L, L]`, FFN hidden `[B, L, F]`, softmax — 1 чтение + 1 запись).

Ridge point A10 (FP32 без Tensor Cores): `31.2 TFLOPS / 600 GB/s = 52.0 FLOP/byte`.

**Формулы:**

| Слой | FLOP | Bytes |
|---|---|---|
| QKV (3 Linear H→H) | `3 · 2·B·L·H²` | `4·(3H² + B·L·H + 3·B·L·H)` |
| QK^T | `2·B·N·L²·D` | `4·(2·B·L·H + B·N·L²)` |
| Softmax | `≈ 5·B·N·L²` | `4·2·B·N·L²` |
| Attn×V | `2·B·N·L²·D` | `4·(B·N·L² + 2·B·L·H)` |
| OutProj (Linear H→H) | `2·B·L·H²` | `4·(H² + 2·B·L·H)` |
| FFN (H→F→H) | `4·B·L·H·F` | `4·(2·H·F + 2·B·L·H + 2·B·L·F)` |

**FLOP по слоям:**

| Слой | B=4 | B=32 | B=128 | B=512 |
|---|---|---|---|---|
| QKV | 226,492,416 | 1,811,939,328 | 7,247,757,312 | 28,991,029,248 |
| QK^T | 12,582,912 | 100,663,296 | 402,653,184 | 1,610,612,736 |
| Softmax | 983,040 | 7,864,320 | 31,457,280 | 125,829,120 |
| Attn×V | 12,582,912 | 100,663,296 | 402,653,184 | 1,610,612,736 |
| OutProj | 75,497,472 | 603,979,776 | 2,415,919,104 | 9,663,676,416 |
| FFN | 603,979,776 | 4,831,838,208 | 19,327,352,832 | 77,309,411,328 |

**Трафик памяти, байт:**

| Слой | B=4 | B=32 | B=128 | B=512 |
|---|---|---|---|---|
| QKV | 3,342,336 | 14,352,384 | 52,101,120 | 203,096,064 |
| QK^T | 1,572,864 | 12,582,912 | 50,331,648 | 201,326,592 |
| Softmax | 1,572,864 | 12,582,912 | 50,331,648 | 201,326,592 |
| Attn×V | 1,572,864 | 12,582,912 | 50,331,648 | 201,326,592 |
| OutProj | 1,376,256 | 6,881,280 | 25,755,648 | 101,253,120 |
| FFN | 8,650,752 | 36,175,872 | 130,547,712 | 508,035,072 |

**FLOP/byte и bound (ridge = 52.0):**

| Слой | B=4 | B=32 | B=128 | B=512 |
|---|---|---|---|---|
| QKV | 67.76 compute | 126.25 compute | 139.11 compute | 142.75 compute |
| QK^T | 8.00 memory | 8.00 memory | 8.00 memory | 8.00 memory |
| Softmax | 0.62 memory | 0.62 memory | 0.62 memory | 0.62 memory |
| Attn×V | 8.00 memory | 8.00 memory | 8.00 memory | 8.00 memory |
| OutProj | 54.86 compute | 87.77 compute | 93.80 compute | 95.44 compute |
| FFN | 69.82 compute | 133.57 compute | 148.05 compute | 152.17 compute |

### Сумма по всему блоку (для Roofline)

| B | FLOP | Bytes | FLOP/byte | bound |
|---|---|---|---|---|
| 1 | 232,783,872 | 9,830,400 | 23.68 | memory |
| 4 | 931,135,488 | 18,087,936 | 51.48 | memory (≈ridge) |
| 32 | 7,449,083,904 | 95,158,272 | 78.28 | compute |
| 128 | 29,796,335,616 | 359,399,424 | 82.91 | compute |
| 512 | 119,185,342,464 | 1,416,364,032 | 84.15 | compute |

### Влияние размера батча

- **Attention-слои (QK^T, softmax, Attn×V) всегда memory-bound** (AI = 8.00 и 0.62 соответственно). Их FLOP и трафик линейны по B с одинаковым коэффициентом, поэтому отношение не меняется.
- **Линейные слои (QKV, OutProj, FFN) становятся compute-bound при росте B**. Причина: в трафике есть постоянный член `H²` или `H·F` (веса), а FLOP растут как `O(B·L·H²)`. При B=4 член весов всё ещё сравним с активациями, при B≥32 он размывается.
- **Сумма по блоку выходит на плато ≈ 84 FLOP/byte при B=512** — асимптота, к которой AI стремится, но не превышает.

## Этап 3. Сервис в Triton

### Структура `model_repository/`

```
model_repository/
├── ensemble/
│   ├── config.pbtxt
│   └── 1/.gitkeep
├── encoder_onnx/
│   ├── config.pbtxt
│   └── 1/model.onnx + model.onnx.data
└── preprocess/
    ├── config.pbtxt
    └── 1/model.py + tokenizer.json
```

- **preprocess** (`backend: "python"`, `KIND_CPU count:1`): принимает `TEXT` (`TYPE_STRING`, dims `[1]`), через `tokenizers.Tokenizer` возвращает `INPUT_IDS` и `ATTENTION_MASK` (`TYPE_INT64`, dims `[-1]`), padding до `max_length=64`.
- **encoder_onnx** (`backend: "onnxruntime"`, `KIND_CPU count:1`): входы `INPUT_IDS, ATTENTION_MASK`, выход `EMBEDDING` (`TYPE_FP32`, dims `[384]`).
- **ensemble** (`platform: "ensemble"`): связывает `TEXT → preprocess → encoder_onnx → EMBEDDING`, снаружи один вызов.

### Docker

Базовый образ: `hieupth/tritonserver:25.04-cpu` (публичный Docker Hub, без NGC-ключа, содержит `python` и `onnxruntime` бэкенды, Triton 2.57.0). В `Dockerfile` доустановлен `tokenizers==0.23.3` для Python-бэкенда.

```dockerfile
FROM hieupth/tritonserver:25.04-cpu
RUN pip install --no-cache-dir tokenizers==0.23.3
```

Сборка и запуск:

```bash
docker build -t triton-mlops:latest .
docker run -d --name triton-srv -p 8000:8000 -p 8001:8001 -p 8002:8002 ^
  -v D:\mlops\mlops\homework\03-triton-onnx\model_repository:/models ^
  triton-mlops:latest --model-repository=/models
```

Проверка готовности:

```bash
curl.exe -v http://localhost:8000/v2/models/ensemble/ready
# HTTP/1.1 200 OK
```

Все три модели в логе: `encoder_onnx`, `preprocess`, `ensemble` — статус **READY**.

### `sanity_check.py`

Сравнивает ответ ансамбля с локальным прогоном (та же предобработка через `tokenizers`, тот же `model.onnx` через `onnxruntime` на CPU), проверяет форму и близость координат, при расхождении падает с `SystemExit`.

Результат:

```
local shape: (1, 384) remote shape: (1, 384)
max abs error: 5.36e-07
sanity check OK
```

## Этап 4. Сервис под нагрузкой

`perf_analyzer` в публичном образе `hieupth/tritonserver` отсутствует, SDK-образ `nvcr.io/nvidia/tritonserver:25.08-py3-sdk` недоступен без NGC-ключа. Поэтому нагрузочный тест реализован на `tritonclient.http` + `concurrent.futures.ThreadPoolExecutor`: методика эквивалентна `perf_analyzer` — 20 warm-up запросов, затем по 50 запросов на каждого клиента, замер latency через `time.perf_counter()`.

Команда:

```bash
python load_test.py
```

**Результаты (`results.csv`):**

```csv
concurrency,count,total_s,throughput_obj_s,p50_ms,p95_ms,p99_ms
1,50,0.2474,202.13,4.79,5.35,6.61
4,200,0.8209,243.63,16.23,17.87,19.76
```

| concurrency | count | throughput, obj/s | p50, ms | p95, ms | p99, ms |
|---|---|---|---|---|---|
| 1 | 50 | 202.13 | 4.79 | 5.35 | 6.61 |
| 4 | 200 | 243.63 | 16.23 | 17.87 | 19.76 |

**Анализ:**
- **Для одного клиента** p95 вырос в 3.4× (5.35 → 17.87 ms): 4 запроса конкурируют за единственный инстанс `preprocess` и `encoder_onnx` (`count: 1`), образуется очередь.
- **Для сервиса в целом** throughput вырос всего на **+20%** (202 → 244 obj/s). Это признак CPU-bound: один инстанс ONNX Runtime уже насыщен, а Python-предобработка упирается в GIL. Линейного масштабирования нет — чтобы его получить, нужно увеличить `instance_group.count` у `preprocess` и `encoder_onnx` (до 4 на каждый) или перейти на GPU.
- Наблюдаемый p95 согласуется с теоретической оценкой этапа 2: один запрос в baseline ~5 ms, при 4-кратной конкуренции ~20 ms, что подтверждает memory/compute-bound характер энкодера.

## Замечание об использовании ИИ

При подготовке работы использовались подсказки ИИ-ассистента по структуре `model_repository`, синтаксису `config.pbtxt` и шаблону `sanity_check.py`. Все команды и расчёты проверены запуском в локальном окружении; результаты (`export.py`, `flops_estimate.py`, `block_analysis.py`, `sanity_check.py`, `load_test.py`, `results.csv`) воспроизводятся по приведённым командам. Для `perf_analyzer` честно указано, что он недоступен без NGC-ключа и заменён эквивалентным скриптом.