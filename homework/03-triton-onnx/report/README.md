# ДЗ-3. all-MiniLM-L6-v2 в ONNX и Triton

Сервис принимает строку и возвращает эмбеддинг текста размерности **384**. Модель [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), ревизия `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.

## Окружение

| | |
|---|---|
| Машина | Linux x86_64, AMD EPYC 7763, лимит контейнера 16 CPU |
| Python, менеджер | 3.12.11, uv 0.12.0 |
| Экспорт | torch 2.9.1+cpu, transformers 4.57.3, onnx 1.20.0, onnxscript 0.7.2, onnxruntime 1.23.2, thop 0.1.1.post2209072238 |
| Клиент | tritonclient[http] 2.60.0, numpy 2.3.5 |
| Сервер | `nvcr.io/nvidia/tritonserver:25.08-py3` (Triton 2.60.0, Python 3.12.3), tokenizers 0.22.2 |
| Нагрузка | perf-analyzer 2.60.0 из PyPI внутри того же образа |

Все версии Python-пакетов закреплены в `pyproject.toml` и `uv.lock`.

На машине, где я делал замеры, нет Docker и root. Поэтому образ `tritonserver:25.08-py3` я запускал через [udocker](https://github.com/indigo-dc/udocker) в режиме P1 (без изоляции сети). Внутри стоит тот же `pip install tokenizers==0.22.2`, что и в `Dockerfile`. Для обычного Docker приложены `Dockerfile` и `compose.yaml`; оба варианта приведены ниже.

## Команды

```bash
cd homework/03-triton-onnx
uv sync

# Веса и токенизатор с закреплённой ревизией (export.py скачивает их сам, если кэша нет)
uv run hf download sentence-transformers/all-MiniLM-L6-v2 --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41

# 1. Экспорт: model_repository/minilm-onnx/1/model.onnx и minilm-tokenizer/1/tokenizer.json, сверка B=1 и B=4
uv run python export.py

# 2. THOP и таблица Roofline
uv run python flops.py

# 3. Triton в Docker
docker compose up -d --build --wait
curl -sf localhost:8000/v2/models/minilm-ensemble/ready && echo ready
uv run python sanity_check.py --url localhost:8000

# 4. Нагрузка из SDK-образа в сети сервера
docker run --rm --network container:$(docker compose ps -q triton) -v "$PWD:/work" -w /work \
  nvcr.io/nvidia/tritonserver:25.08-py3-sdk \
  perf_analyzer -m minilm-ensemble -i http -u localhost:8000 -b 1 \
  --input-data inputs.json --concurrency-range 1:4:3 --percentile=95 -f report/results.csv
```

Как запускал на самом деле, через udocker:

```bash
pip install udocker && udocker install
udocker pull nvcr.io/nvidia/tritonserver:25.08-py3
udocker create --name=triton nvcr.io/nvidia/tritonserver:25.08-py3
udocker setup --execmode=P1 triton
udocker run triton python3 -m pip install tokenizers==0.22.2 perf-analyzer==2.60.0
udocker run -v "$PWD/model_repository:/models" triton tritonserver --model-repository=/models \
  --disable-auto-complete-config --http-port=8510 --grpc-port=8511 --metrics-port=8512
curl -sf localhost:8510/v2/models/minilm-ensemble/ready   # HTTP 200
uv run python sanity_check.py --url localhost:8510
# прогрев: 20 запросов curl в /v2/models/minilm-ensemble/infer
udocker run -v "$PWD:/work" triton bash -c 'cd /work && perf_analyzer -m minilm-ensemble -i http \
  -u localhost:8510 -b 1 --input-data inputs.json --concurrency-range 1:4:3 --percentile=95 -f report/results.csv'
```

## 1. Экспорт и проверка чисел

`export.py` загружает BERT-энкодер (`AutoModel`, `attn_implementation="eager"`) и оборачивает его в `MeanPoolEncoder`, модель в `eval()`. Эмбеддинг строится так же, как в sentence-transformers для этой модели: среднее скрытых состояний последнего слоя по токенам с `ATTENTION_MASK = 1`, затем L2-нормировка. Исходная размерность 384 сохранена.

Экспорт идёт через `torch.onnx.export(dynamo=True, opset_version=18)` на синтетическом батче `[2, 12]` (случайные id, у второго объекта хвост закрыт маской). Ось батча и длина последовательности динамические: `batch ∈ [1, 1024]`, `seq ∈ [2, 256]`. Длина 1 не допускается: dynamo специализирует этот случай, а в реальном тексте всегда есть `[CLS]` и `[SEP]`.

| Тензор | Тип | Форма |
|---|---|---|
| `TOKEN_IDS` | int64 | `[batch, seq]` |
| `ATTENTION_MASK` | int64 | `[batch, seq]` |
| `EMBEDDING` | float32 | `[batch, 384]` |

Один и тот же `model.onnx`, реальные тексты, одинаковые входы для PyTorch и ONNX Runtime, проверка через `check_export`:

| Батч | Вход | Выход | Максимальная абсолютная ошибка |
|---|---|---|---:|
| B=1 | `[1, 14]` | `[1, 384]` | 1.42e-07 |
| B=4 | `[4, 18]`, с дополнением | `[4, 384]` | 1.53e-07 |

## 2. Оценка вычислений

**THOP**, вход `TOKEN_IDS` и `ATTENTION_MASK` формы `[1, 128]`: **1.362 GMAC = 2.723 GFLOP**, 10.80 M параметров (эмбеддинги учтены в параметрах, но не в операциях).

| Что учёл счётчик | GMAC |
|---|---:|
| `nn.Linear` (Q, K, V, out, FFN ×2 в 6 блоках + pooler) | 1.3591 |
| `nn.LayerNorm` | 0.0026 |

THOP считает только модули из своего списка. Матричные умножения `QKᵀ` и `PV` в attention — это вызовы `torch.matmul`, а не модули, поэтому их нет. Нет и softmax, GELU, сложений, поиска в таблице эмбеддингов и mean pooling. По формулам ниже матричные умножения шести блоков дают 2.869 GFLOP. Это на 0.15 GFLOP больше, чем у THOP, и разница как раз приходится на `QKᵀ` и `PV`.

**Roofline одного блока** (d = 384, 12 голов по 32, FFN 1536, L = 128, FP32 по 4 байта). Для каждого слоя считаются одно чтение входов и весов и одна запись выхода; кэш и слияние операций не учитываются. Формулы в `flops.py`:

- Linear n→m: FLOP = 2·B·L·n·m; трафик = 4·(B·L·n + n·m + m + B·L·m)
- `QKᵀ`: FLOP = 2·B·H·L²·d_h; трафик = 4·(2·B·L·d + B·H·L²); `PV`: столько же FLOP, трафик = 4·(B·H·L² + 2·B·L·d)
- Softmax: 5 FLOP на элемент `[B, H, L, L]`, чтение и запись; GELU: 8 FLOP на элемент `[B, L, 1536]`; Add + LayerNorm: 10 FLOP на элемент `[B, L, 384]`, чтение двух входов, γ и β, запись

Для блока учтены промежуточные тензоры Q, K, V `[B, L, 384]`, матрица внимания `[B, 12, L, L]` до и после softmax, контекст `[B, L, 384]`, выходы Add + LayerNorm и FFN `[B, L, 1536]`. Каждый пишется один раз и читается один раз следующим слоем.

A10: 31.2 TFLOP/с FP32 без Tensor Cores, 600 ГБ/с, порог **31.2·10¹² / 600·10⁹ = 52 FLOP/байт**.

| Слой и формы | B | FLOP | Трафик, байт | FLOP/байт | Ограничение на A10 |
|---|---:|---:|---:|---:|---|
| Linear QKV 384→1152 | 4 | 4.530e+08 | 4.920e+06 | 92.1 | вычисления |
| Linear QKV 384→1152 | 32 | 3.624e+09 | 2.694e+07 | 134.5 | вычисления |
| Linear QKV 384→1152 | 128 | 1.450e+10 | 1.024e+08 | 141.5 | вычисления |
| Linear QKV 384→1152 | 512 | 5.798e+10 | 4.044e+08 | 143.4 | вычисления |
| QKᵀ, 12×[L,32]·[32,L] | 4 | 5.033e+07 | 4.719e+06 | 10.7 | память |
| QKᵀ, 12×[L,32]·[32,L] | 32 | 4.027e+08 | 3.775e+07 | 10.7 | память |
| QKᵀ, 12×[L,32]·[32,L] | 128 | 1.611e+09 | 1.510e+08 | 10.7 | память |
| QKᵀ, 12×[L,32]·[32,L] | 512 | 6.442e+09 | 6.040e+08 | 10.7 | память |
| Softmax [B,12,L,L] | 4 | 3.932e+06 | 6.291e+06 | 0.6 | память |
| Softmax [B,12,L,L] | 32 | 3.146e+07 | 5.033e+07 | 0.6 | память |
| Softmax [B,12,L,L] | 128 | 1.258e+08 | 2.013e+08 | 0.6 | память |
| Softmax [B,12,L,L] | 512 | 5.033e+08 | 8.053e+08 | 0.6 | память |
| PV, 12×[L,L]·[L,32] | 4 | 5.033e+07 | 4.719e+06 | 10.7 | память |
| PV, 12×[L,L]·[L,32] | 32 | 4.027e+08 | 3.775e+07 | 10.7 | память |
| PV, 12×[L,L]·[L,32] | 128 | 1.611e+09 | 1.510e+08 | 10.7 | память |
| PV, 12×[L,L]·[L,32] | 512 | 6.442e+09 | 6.040e+08 | 10.7 | память |
| Linear out 384→384 | 4 | 1.510e+08 | 2.164e+06 | 69.8 | вычисления |
| Linear out 384→384 | 32 | 1.208e+09 | 1.317e+07 | 91.7 | вычисления |
| Linear out 384→384 | 128 | 4.832e+09 | 5.092e+07 | 94.9 | вычисления |
| Linear out 384→384 | 512 | 1.933e+10 | 2.019e+08 | 95.7 | вычисления |
| Add + LayerNorm | 4 | 1.966e+06 | 2.362e+06 | 0.8 | память |
| Add + LayerNorm | 32 | 1.573e+07 | 1.888e+07 | 0.8 | память |
| Add + LayerNorm | 128 | 6.291e+07 | 7.550e+07 | 0.8 | память |
| Add + LayerNorm | 512 | 2.517e+08 | 3.020e+08 | 0.8 | память |
| Linear FFN 384→1536 | 4 | 6.040e+08 | 6.298e+06 | 95.9 | вычисления |
| Linear FFN 384→1536 | 32 | 4.832e+09 | 3.382e+07 | 142.9 | вычисления |
| Linear FFN 384→1536 | 128 | 1.933e+10 | 1.282e+08 | 150.8 | вычисления |
| Linear FFN 384→1536 | 512 | 7.731e+10 | 5.057e+08 | 152.9 | вычисления |
| GELU [B,L,1536] | 4 | 6.291e+06 | 6.291e+06 | 1.0 | память |
| GELU [B,L,1536] | 32 | 5.033e+07 | 5.033e+07 | 1.0 | память |
| GELU [B,L,1536] | 128 | 2.013e+08 | 2.013e+08 | 1.0 | память |
| GELU [B,L,1536] | 512 | 8.053e+08 | 8.053e+08 | 1.0 | память |
| Linear FFN 1536→384 | 4 | 6.040e+08 | 6.293e+06 | 96.0 | вычисления |
| Linear FFN 1536→384 | 32 | 4.832e+09 | 3.382e+07 | 142.9 | вычисления |
| Linear FFN 1536→384 | 128 | 1.933e+10 | 1.282e+08 | 150.8 | вычисления |
| Linear FFN 1536→384 | 512 | 7.731e+10 | 5.057e+08 | 152.9 | вычисления |
| Add + LayerNorm | 4 | 1.966e+06 | 2.362e+06 | 0.8 | память |
| Add + LayerNorm | 32 | 1.573e+07 | 1.888e+07 | 0.8 | память |
| Add + LayerNorm | 128 | 6.291e+07 | 7.550e+07 | 0.8 | память |
| Add + LayerNorm | 512 | 2.517e+08 | 3.020e+08 | 0.8 | память |
| **Блок целиком** | 4 | 1.927e+09 | 4.642e+07 | 41.5 | память |
| **Блок целиком** | 32 | 1.541e+10 | 3.217e+08 | 47.9 | память |
| **Блок целиком** | 128 | 6.166e+10 | 1.265e+09 | 48.7 | память |
| **Блок целиком** | 512 | 2.466e+11 | 5.040e+09 | 48.9 | память |

**Как размер батча влияет на слой Linear QKV.** Пусть T = B·L — число токенов. Интенсивность равна 2·T·n·m / 4·(T·(n+m) + n·m). Веса читаются один раз на весь батч, поэтому с ростом T их доля в трафике падает, и интенсивность растёт до предела 2·n·m / 4·(n+m) = 144 FLOP/байт. Порог 52 пересекается при T ≈ 163 токенах. При L = 128 это B ≥ 2, поэтому уже при B = 4 слой упирается в вычисления. При коротких текстах и B = 1 (T = 17, как у контрольного примера) интенсивность около 8 FLOP/байт, и тот же слой ограничен памятью.

У `QKᵀ` и `PV` нет весов: и FLOP, и трафик пропорциональны B, поэтому интенсивность 10.7 не зависит от батча и всегда ниже порога. Её определяет d_h = 32: на каждую ячейку матрицы `[L, L]` приходится всего 2·32 FLOP. Softmax, GELU и LayerNorm поэлементные, у них меньше 1 FLOP/байт. Блок в целом приближается к 49 FLOP/байт, но остаётся чуть ниже порога. Причина — матрица внимания `[B, 12, L, L]`, которая без слияния операций (как во FlashAttention) пишется и читается три раза.

## 3. Сервис в Triton

```text
TEXT (BYTES [1]) → minilm-tokenizer (Python, KIND_CPU) → TOKEN_IDS, ATTENTION_MASK (INT64 [1, L])
                 → minilm-onnx (onnxruntime_onnx, KIND_CPU, 2 потока) → EMBEDDING (FP32 [1, 384])
```

| Каталог | Что внутри |
|---|---|
| `model_repository/minilm-tokenizer/` | `config.pbtxt`, `1/model.py`; `1/tokenizer.json` создаёт `export.py` |
| `model_repository/minilm-onnx/` | `config.pbtxt`, `max_batch_size: 8`; `1/model.onnx` создаёт `export.py` |
| `model_repository/minilm-ensemble/` | `config.pbtxt`, `1/.gitkeep` |

Предобработка использует `tokenizers` и тот же `tokenizer.json` той же ревизии. В файле записано дополнение до 128, поэтому `model.py` его отключает и обрезает текст до 256 токенов, как `max_seq_length` в sentence-transformers. Веса и ONNX в Git не попадают (`.gitignore`).

Результаты:

- `GET /v2/models/minilm-ensemble/ready` вернул HTTP 200, все три модели в состоянии `READY`.
- `sanity_check.py` отправляет `sample.txt` в ансамбль. Локально он токенизирует тот же текст через `AutoTokenizer` той же ревизии (независимо от `tokenizers` в Triton) и прогоняет его через `model.onnx` в ONNX Runtime. Сравнение идёт через `check_export`: форма `[1, 384]`, допуски `rtol=1e-3`, `atol=1e-4`. При расхождении скрипт завершается с ненулевым кодом.

```text
Текст: 'Triton returns one normalized sentence embedding for this control text.', токенов: 17
Форма ответа Triton: (1, 384), норма: 1.000000
Максимальная абсолютная ошибка Triton vs локальный ONNX Runtime: 0.00e+00
OK
```

## 4. Сервис под нагрузкой

`inputs.json` содержит настоящую строку из `sample.txt`. Перед замером отправлено 20 прогревочных запросов. В каждом запросе один объект (`-b 1`). Данные, сервер и один экземпляр каждой модели одинаковы в обоих режимах. Полный CSV лежит в [results.csv](results.csv).

Устройство: CPU AMD EPYC 7763 (лимит 16 CPU), ONNX Runtime с `intra_op_thread_count: 2`, без GPU.

| Одновременных запросов | Пропускная способность, объектов/с | p50, мс | Клиентский p95, мс | Очередь перед `minilm-onnx`, мс | Вычисление `minilm-onnx`, мс |
|---:|---:|---:|---:|---:|---:|
| 1 | 184.4 | 5.29 | **6.12** | 0.17 | 3.61 |
| 4 | 256.4 | 15.30 | **17.74** | 10.25 | 3.63 |

**Что изменилось.** Для одного клиента запрос стал в 2.9 раза медленнее: p95 вырос с 6.1 до 17.7 мс. Время самого энкодера почти не изменилось (3.6 мс). Весь прирост — очередь перед единственным экземпляром `minilm-onnx`: в среднем 10.2 мс против 0.2 мс. Запросы обрабатываются по одному, и каждый ждёт, пока энкодер закончит с тремя другими.

Для сервиса в целом пропускная способность выросла на 39%, со 184 до 256 объектов/с. При одном клиенте энкодер простаивает, пока идут HTTP, токенизация (~0.8 мс) и передача ответа. При четырёх клиентах эти этапы перекрываются с работой энкодера, и он загружен почти постоянно. Предел — 1 / 3.6 мс ≈ 275 объектов/с, мы получили 256. Дальше пропускную способность можно поднять вторым экземпляром энкодера или динамическим батчингом, но по Roofline выше короткие одиночные запросы на CPU используют вычислитель неэффективно.

## Использование ИИ

Код и отчёт подготовлены с помощью ИИ-ассистента (Claude Code). Все числа в отчёте получены запуском команд выше на описанной машине: экспорт и сверка B=1/B=4, вывод THOP и таблица, готовность ансамбля, `sanity_check.py`, `perf_analyzer`. Порог A10 сверен с datasheet (31.2 TFLOPS FP32, 600 GB/s). Команды для обычного Docker (`docker compose`, SDK-образ) на этой машине не запускались.
