"""Build the report from actual exported, local and (when available) live results."""

import json

from settings import MODEL_ID, REVISION, ROOT

REPORT = ROOT / "report"


def load(name):
    path = REPORT / name
    return json.loads(path.read_text()) if path.exists() else None


def main():
    export = load("export_metrics.json")
    thop = load("thop_metrics.json")
    roof = load("roofline_metrics.json")
    env = load("export_environment.json")
    local = load("local_metrics.json")
    sanity = load("sanity_metrics.json")
    perf = load("performance_metrics.json")
    bench_env = load("benchmark_environment.json")
    if not all((export, thop, roof, env, local)):
        raise RuntimeError("Run prepare.sh / export, profile, roofline, local_check and capture_environment first")
    for measurement in (sanity, perf):
        if measurement and measurement.get("onnx_sha256") != export["onnx_sha256"]:
            raise RuntimeError("Live metrics belong to another ONNX; rerun benchmark.sh")
    status = (
        "Все четыре этапа выполнены; ниже приведены фактические результаты."
        if sanity and perf else
        "Экспорт, численные проверки, THOP и расчёты выполнены. Код Triton подготовлен. "
        "Запуск Docker, live sanity check и нагрузочные замеры ещё не выполнены: "
        "в исходной среде нет Docker CLI/daemon. До сдачи необходимо выполнить "
        "`bash scripts/benchmark.sh` на машине с Docker. Скрипт создаст CSV и обновит этот отчёт."
    )
    parts = ["# ДЗ-3. Текстовые эмбеддинги: ONNX и NVIDIA Triton\n", status + "\n"]
    parts.append(f"""## 1. Модель, веса и контракт

Модель: `{MODEL_ID}`. Ревизия весов и токенизатора: `{REVISION}`.
Ссылка на [зафиксированные файлы модели](https://huggingface.co/{MODEL_ID}/tree/{REVISION}).
Исходная размерность эмбеддинга сохранена: **384**. Используются все 6 блоков MiniLM,
hidden size 384, 12 голов по 32, FFN 1536. Классификатора нет; BERT pooler не используется.

Из представлений токенов вычисляется mean pooling с attention mask:
`mean[b,d] = sum_s(hidden[b,s,d] * mask[b,s]) / max(sum_s(mask[b,s]), 1e-9)`.
Затем выполняется L2-нормализация по 384 координатам. Все вычисления энкодера FP32.
Модель переведена в `eval()` до экспорта и сравнения, инференс — в `torch.inference_mode()`.

Правила входа: WordPiece-токенизатор модели, специальные токены `[CLS]` и `[SEP]`,
обрезка и дополнение `[PAD]` до **128** токенов. Это явное ограничение данного сервиса.
Пустая строка допустима и содержит специальные токены. Сегмент один, token type IDs равны нулю.
Снаружи клиент отправляет UTF-8 строку, токенизация происходит внутри ансамбля.

| Граница | Вход | Выход |
|---|---|---|
| Ансамбль | `TEXT`: BYTES, `[B,1]` | `EMBEDDING`: FP32, `[B,384]` |
| Python backend | `TEXT`: TYPE_STRING, `[B,1]` | `TOKEN_IDS`, `ATTENTION_MASK`: INT64, `[B,128]` |
| ONNX Runtime | `TOKEN_IDS`, `ATTENTION_MASK`: INT64, `[B,128]` | `EMBEDDING`: FP32, `[B,384]` |

В `config.pbtxt` размеры записаны **без** оси батча, поскольку `max_batch_size=512`.
В ONNX динамическая только первая ось. Экспорт: `torch.onnx.export`, `dynamo=True`,
`dynamic_shapes=({{0: batch}}, {{0: batch}})`, `batch=Dim("batch", min=1, max=512)`, opset 18.
Экспортируется синтетический батч из двух объектов, затем проверяется тот же ONNX-файл.

### Воспроизведение

Команды выполняются из `homework/03-triton-onnx/`, Linux x86_64 / WSL, Python 3.12.
Нужны интернет для весов и образов, Docker Engine с Compose v2 для сервиса.
GPU не нужен: энкодер работает на CPU.

Полный запуск:

```bash
bash scripts/run_all.sh
```

Отдельно подготовка и численные проверки:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.8.0+cpu' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false
python download_model.py
python export.py
python profile_model.py
python roofline.py
python local_check.py
python capture_environment.py
python -m pip freeze > report/requirements.lock.txt
python render_report.py
```

`download_model.py` получает веса через `snapshot_download(..., revision=REVISION)`.
`export.py` загружает эти предобученные веса через `SentenceEncoder`; локальный файл
`provenance.json` проверяется на точное совпадение ID и ревизии из `settings.py`.
Токенизатор сохраняется в каталоге версии Python-модели. Повторный запуск сервера
не требует доступа к Hugging Face. Веса, tokenizer assets и ONNX не добавляются в Git.

### Проверка экспорта

Допуски из предоставленного `check_export.py`: `rtol=1e-3`, `atol=1e-4`.
В обоих движках используются одни и те же массивы TOKEN_IDS и ATTENTION_MASK.
Проверены форма, все координаты и отсутствие NaN/Inf.

| B | Форма | Максимальная абсолютная ошибка |
|---:|---|---:|
""")
    for row in export["checks"]:
        parts.append(f"| {row['batch']} | `{row['shape']}` | {row['max_abs_error']:.9e} |\n")
    parts.append(f"""
SHA-256 проверенного ONNX: `{export['onnx_sha256']}`.
Он вычислен до проверок и повторно после них; файл не менялся.
Лог: `report/export.log`, машинные результаты: `report/export_metrics.json`.
Полный ONNX checker также завершился успешно.

Дополнительная локальная проверка (`local_check.py`): Python/Rust tokenizer побитово
совпадает с `AutoTokenizer` для английской, пустой, Unicode-строки и строки длиннее лимита.
Для этих текстов PyTorch и ONNX совпадают при B=1 и B=4; проверена L2-норма.
Все три конфигурации распарсены protobuf-схемой Triton 2.60.0, имена/типы/формы
сопоставлены с ONNX и друг с другом. Это **локальные** проверки, отдельно от live Triton.
См. `report/local_metrics.json` и `report/local_check.log`.

## 2. THOP, FLOP и Roofline

Вход THOP при B=1: `TOKEN_IDS [1,128]`, `ATTENTION_MASK [1,128]`, оба INT64.
Параметров энкодера без неиспользуемого BERT pooler: **{thop['parameters']:,}**.
THOP: **{thop['macs']:,} MAC**, или **{thop['flops']:,} FLOP = {thop['flops']/1e9:.9f} GFLOP**.
Для всех матричных умножений один MAC считается за два FLOP.

Счётчик учитывает Linear-проекции Q/K/V, выходную проекцию attention, оба Linear FFN,
`QK^T` и `AV` во всех шести блоках. Для `BertSelfAttention` добавлен THOP hook:
`3*B*S*H² + 2*B*S²*H` MAC. Поскольку custom hook заменяет учёт дочерних модулей,
он включает и Q/K/V; они не теряются и не считаются дважды.
Остальные Linear учитываются отдельным hook. Сумма THOP проверена аналитически:
`6 * (4*B*S*H² + 2*B*S²*H + 2*B*S*H*I)` MAC.

В эту THOP-оценку **не входят** bias, lookup эмбеддингов, LayerNorm, softmax,
GELU, residual add, маска, mean pooling и L2-нормализация. Для LayerNorm задан
нулевой hook, чтобы не смешивать MAC и скалярные FLOP. Это оценка доминирующих
матричных операций энкодера. В следующей теоретической таблице скалярные операции
внутри блока учтены отдельно; она не обязана совпадать с THOP.
Лог: `report/thop.log`, исходные результаты: `report/thop_metrics.json`.

### Допущения и формулы для одного блока

`S=128`, `H=384`, `A=12`, `d=H/A=32`, `I=1536`.
Обозначения: `N=B*S*H`, `M=B*A*S²`, `U=B*S*I`.
Трафик T считается в байтах: по 4 байта на входы, веса (включая bias) и выходы.
Обращения рассматриваются по отдельным операциям; повторно используемый между
ними тензор записывается и затем читается. Кэш, fusion, transpose-копии, стоимость
аллокатора и детали kernel не учитываются. Маска в этой теоретической FP32-модели
учтена как B*S элементов с идеальным переиспользованием при broadcasting;
реальные входы ONNX имеют INT64. Dropout в eval — тождественная операция.

| Операция | FLOP | T, байт |
|---|---|---|
| Три отдельные проекции Q, K, V | `6*B*S*H² + 3*N` | `4*(6*N + 3*H² + 3*H)` |
| QK^T | `2*B*S²*H` | `4*(2*N + M)` |
| Масштабирование + additive mask | `2*M` | `4*(2*M + B*S)` |
| Softmax | `5*M` | `4*(2*M)` |
| AV | `2*B*S²*H` | `4*(M + 2*N)` |
| Выходная проекция attention | `2*B*S*H² + N` | `4*(2*N + H² + H)` |
| Один residual add, всего два | `N` | `4*(3*N)` |
| Один LayerNorm, всего два | `8*N` | `4*(2*N + 2*H)` |
| FFN expand | `2*B*S*H*I + U` | `4*(N + H*I + I + U)` |
| GELU | `8*U` | `4*(2*U)` |
| FFN contract | `2*B*S*I*H + N` | `4*(U + I*H + H + N)` |

Softmax: приблизительно max, subtraction, exp, sum, division — 5 операций на элемент;
GELU: условно 8 операций на элемент для erf-формулы с erf как одной операцией;
LayerNorm: условно 8 операций на элемент с учётом статистик и affine.
Стоимость специальных функций зависит от реализации; это явная аналитическая
аппроксимация, а не аппаратный замер. Статистики строк softmax/LayerNorm считаются
локальными внутри операции и не записываются отдельными глобальными тензорами.

Учтены следующие промежуточные тензоры блока: Q/K/V `[B,12,128,32]`,
scores, masked scores и probabilities `[B,12,128,128]`, context `[B,128,384]`,
attention projection, оба residual-выхода и оба LayerNorm-выхода `[B,128,384]`,
FFN до и после GELU `[B,128,1536]`, FFN output `[B,128,384]`.
Каждый переход между операциями имеет запись и последующее чтение. В итоговой
строке блока residual add и LayerNorm включены по два раза. Input embedding,
финальные pooling и L2 вне блока в этой таблице не рассматриваются.

### Порог NVIDIA A10 и расчётная таблица

Согласно [официальной спецификации NVIDIA A10](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a10/pdf/datasheet-new/nvidia-a10-datasheet.pdf):
обычная FP32-производительность — **31,2 TFLOP/s**, память — **600 GB/s**.
Tensor Cores и sparsity не используются. Порог Roofline:
`31.2e12 / 600e9 = 52 FLOP/байт`. Ниже — ограничение памятью, выше — вычислениями.
Это теоретическое сравнение с A10; фактический сервис запускается на **CPU**.
Трафик в таблице — сумма обращений к памяти, а не необходимая ёмкость RAM/VRAM.

| Слой и формы | B | FLOP | Трафик, байт | FLOP/байт | Ограничение на A10 |
|---|---:|---:|---:|---:|---|
""")
    for row in roof["rows"]:
        label = "вычисления" if row["a10_limit"] == "compute" else "память"
        parts.append(f"| {row['layer_and_shapes']} | {row['batch']} | {row['flops']:,} | {row['traffic_bytes']:,} | {row['flops_per_byte']:.3f} | {label} |\n")
    parts.append("""
Например, для выходной Linear-проекции attention интенсивность растёт примерно
с 69,859 при B=4 до 95,843 FLOP/байт при B=512: одни и те же веса читаются
один раз на операцию, а FLOP растут с B. При больших B стоимость весов
на объект уменьшается, и интенсивность приближается к H/4 ≈ 96 FLOP/байт.
Bias даёт небольшую поправку к пределу. Для QK^T/AV обучаемых весов нет,
FLOP и активации растут пропорционально B, поэтому интенсивность остаётся 10,667.
Softmax, LayerNorm и residual add остаются ограничены памятью в этой модели.

Для блока суммарная интенсивность ниже 52 из-за трафика промежуточных активаций;
это грубая оценка по суммам, а не утверждение, что каждый kernel ограничен памятью.
Фактическое ускорение CPU и возможности слияния операций из неё не следуют.
Батчи 32/128/512 для этих расчётов **не запускались**. Числа воспроизводит
`python roofline.py`; полная таблица также в `report/roofline.csv`.

## 3. Triton: запуск, готовность и sanity check

В `model_repository/` ровно три модели: `text_preprocess`, `text_encoder`,
`ensemble`. У каждой есть `config.pbtxt` и каталог `1/`. У версии ансамбля
есть `.gitkeep`. ONNX создаётся в `text_encoder/1/model.onnx`.
Образ сервера основан на `nvcr.io/nvidia/tritonserver:25.08-py3` (Triton 2.60.0).
Зависимости Python-обработчика установлены в Dockerfile; локальный `preprocessing.py`
копируется в `/app`, доступный через PYTHONPATH. Никаких весов при старте не скачивается.

По одному экземпляру Python и ONNX модели; ONNX — `KIND_CPU`, intra-op=2, inter-op=1.
Dynamic batching не включён, response cache не включён. Для ансамбля instance_group
не задаётся, поскольку он задаёт маршрутизацию, а не отдельный вычислительный backend.

```bash
docker compose up -d --build --wait --wait-timeout 300 triton
curl --fail http://localhost:8000/v2/models/ensemble/ready
source .venv/bin/activate
python sanity_check.py --warmup 20
python client.py 'Machine learning turns data into useful representations.'
```

`sanity_check.py` отправляет исходный текст в ансамбль и сравнивает его ответ с
независимой локальной токенизацией `AutoTokenizer` и тем же ONNX в ORT CPU.
Проверяются B=1 и B=4, точная форма `[B,384]`, все координаты, NaN/Inf,
`rtol=1e-3`, `atol=1e-4`. При несовпадении скрипт завершается ненулевым кодом.
Сначала выполняется 20 запросов прогрева с тем же текстом, что используется под нагрузкой.
""")
    if sanity:
        parts.append("\nLive-проверка готовности и ансамбля выполнена успешно.\n\n| B | Форма | Triton ↔ локальный ORT, max abs error |\n|---:|---|---:|\n")
        for row in sanity["checks"]:
            parts.append(f"| {row['batch']} | `{row['shape']}` | {row['max_abs_error']:.9e} |\n")
        parts.append("\nСм. `report/ready.txt`, `report/sanity_metrics.json`, `report/sanity_check.log`, `report/triton.log`.\n")
    else:
        parts.append("\n**Live-проверка пока не выполнена.** Ожидаемые файлы `ready.txt` и `sanity_metrics.json` появятся после `bash scripts/benchmark.sh`. Локальные проверки не подменяют запуск сервера.\n")
    parts.append("""
## 4. Нагрузка: concurrency=1 и concurrency=4

В `inputs.json` записана настоящая строка:
`Machine learning turns data into useful representations.`
В каждом запросе один объект, `-b 1`. Тот же файл и тот же сервер используются
для двух опытов без перезапуска и изменения конфигурации. Меняется только число
одновременных запросов. Загрузка весов, старт контейнера и прогрев не входят в замеры.

Автоматический запуск после подготовки:

```bash
bash scripts/benchmark.sh
```

Основная команда из скрипта:

```bash
docker compose run --rm perf \
  -m ensemble -i http -u triton:8000 -b 1 \
  --input-data inputs.json --concurrency-range 1:4:3 --percentile=95 \
  --measurement-mode time_windows --measurement-interval 5000 \
  --stability-percentage 10 --max-trials 20 \
  -f report/results.csv
python summarize_results.py
python render_report.py
```

Perf Analyzer запускается из `nvcr.io/nvidia/tritonserver:25.08-py3-sdk`,
в той же Compose-сети, адрес сервера `triton:8000`.
CSV сохраняет `p95 latency` в **микросекундах**; для отчёта значение делится на 1000.
При batch size=1 `Inferences/Second` соответствует объектам/с.
Клиентский p95 охватывает весь запрос: HTTP, очереди, токенизацию и ONNX,
а не только время работы энкодера. Около 95% ответов укладываются в это время.
""")
    if perf:
        if not (sanity and bench_env):
            raise RuntimeError("Performance results require live sanity metrics and benchmark environment")
        first, fourth = perf["results"]
        ratio = fourth["objects_per_second"] / first["objects_per_second"]
        latency_ratio = fourth["client_p95_ms"] / first["client_p95_ms"]
        parts.append(f"\nУстройство замера: CPU **{bench_env['cpu_model']}**, видимых логических CPU: {bench_env['logical_cpus_visible']}.\n\n")
        parts.append("| Одновременных запросов | Объектов в запросе | Объектов/с | Клиентский p95, мс |\n|---:|---:|---:|---:|\n")
        for row in perf["results"]:
            parts.append(f"| {row['concurrency']} | 1 | {row['objects_per_second']:.3f} | {row['client_p95_ms']:.3f} |\n")
        throughput_direction = "увеличилась" if ratio >= 1 else "уменьшилась"
        latency_direction = "увеличилось" if latency_ratio >= 1 else "уменьшилось"
        parts.append(f"""
При переходе с одного на четыре параллельных запроса суммарная пропускная способность
{throughput_direction}: отношение C4/C1 = **{ratio:.3f}**. Время ответа для отдельного
запроса по p95 {latency_direction}: отношение C4/C1 = **{latency_ratio:.3f}**.
Это две разные характеристики: сервис в целом обрабатывает объекты с измеренной
скоростью, а каждый клиент ждёт свой ответ. Единственный экземпляр ONNX обрабатывает
запросы последовательно, при конкуренции появляется очередь; предобработка и HTTP
могут перекрываться с инференсом. Поэтому рост concurrency не означает ускорение
одного запроса и не гарантирует четырёхкратный рост throughput. Точную причину
разницы без профилирования CPU/планировщика по этим двум опытам установить нельзя.

Исходный CSV: `report/results.csv`; сводка и хеши входа/конфигураций:
`report/performance_metrics.json`. Команда не меняет instances, потоки или данные
между опытами. При нестабильных измерениях Perf Analyzer завершится ошибкой,
результат нужно повторить на менее загруженном хосте.
""")
    else:
        parts.append("\n**Замеры ещё не выполнены; CSV и чисел throughput/p95 нет.** Их нельзя вывести из FLOP или выдать локальный ORT за нагрузку Triton. Для завершения этапа требуется `bash scripts/benchmark.sh`; отчёт после этого заполнится реальными значениями и сравнением.\n")
    parts.append(f"""
## 5. Среда и зависимости

Экспорт и локальные проверки: `{env['platform']}`, Python **{env['python']}**,
CPU **{env['cpu_model']}**, видимых логических CPU: **{env['logical_cpus_visible']}**.
Это сведения о среде проверок; устройство нагрузочного теста фиксируется отдельно.

| Пакет | Проверенная версия |
|---|---|
""")
    for name, version in env["versions"].items():
        parts.append(f"| {name} | {version} |\n")
    parts.append("""
`onnx-ir==0.1.9` закреплён явно для совместимости с PyTorch 2.8 / ONNXScript 0.4.
Полный lock зависимостей экспорта: `report/requirements.lock.txt`.
Для повторения именно этих транзитивных версий после установки CPU torch:
`python -m pip install -r report/requirements.lock.txt`.
После запуска Docker сохраняются версия Docker/Compose, образы, зависимости
Python внутри сервера, версия Perf Analyzer, лог сервера и среда замера.
CPU квота может отличаться от числа видимых процессоров; настройки хоста и фоновая
нагрузка влияют на результат, минимальный порог скорости не требуется.


Источники:

- [Модель и официальный pooling](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [PyTorch 2.8 ONNX](https://docs.pytorch.org/docs/2.8/onnx.html)
- [THOP](https://github.com/ultralytics/thop)
- [NVIDIA A10 datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a10/pdf/datasheet-new/nvidia-a10-datasheet.pdf)
- [Triton model repository](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_repository.html)
- [Triton ensembles](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/ensemble_models.html)
- [Python backend](https://github.com/triton-inference-server/python_backend/tree/r25.08)
- [Perf Analyzer input data](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_analyzer/docs/input_data.html)
- [CSV latency units, r25.08 report_writer.cc](https://github.com/triton-inference-server/perf_analyzer/blob/r25.08/src/report_writer.cc)
""")
    (REPORT / "README.md").write_text("".join(parts), encoding="utf-8")
    print("Updated report/README.md from actual available metrics")


if __name__ == "__main__":
    main()
