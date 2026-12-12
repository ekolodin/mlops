# Практика: приближённый поиск соседей

Сегодня на занятии мы сравним точный поиск с Annoy, IVF, IVF-PQ и HNSW. На запросах CLINC150 проверим, как параметры индекса меняют полноту соседей, задержку и размер хранимых данных.

- `prepare_embeddings.py` скачивает тексты и сохраняет нормированные эмбеддинги.
- `benchmarks.py` строит индексы, сравнивает настройки и сохраняет таблицы и графики.

## Запуск

Выполняйте команды из этой папки.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Подготовьте данные:

```bash
python prepare_embeddings.py
```

Скрипт использует `all-MiniLM-L6-v2` без проекций размерности. В `artifacts/embeddings.npz` появятся 15 000 векторов базы, 300 validation-запросов и 600 test-запросов. Каждый вектор содержит 384 числа. Ревизии данных, модели и версии библиотек сохраняются в `artifacts/embeddings.json`.

Запустите сравнение:

```bash
python benchmarks.py
```

В терминале появятся примеры найденных текстов, таблица настроек на validation и итоговая таблица test. В `results/` сохранятся CSV, два PNG-графика и сведения об окружении. Для повторного сравнения пересчитывать эмбеддинги не нужно.

Отдельный метод можно показать вместе с точным эталоном Flat:

```bash
python benchmarks.py --index flat
python benchmarks.py --index annoy
python benchmarks.py --index ivf
python benchmarks.py --index pq
python benchmarks.py --index hnsw
```

У `pq` сравниваются обычный IVF-PQ и переранжирование 100 кандидатов по исходным векторам. Параметры опытов видны в `build_indexes()`: `search_k` для Annoy, `nprobe` для IVF/PQ и `efSearch` для HNSW. Результаты отдельных запусков сохраняются с префиксом метода.

Дополнительно можно изменить требуемый Recall или сравнить batch 1, 32 и 128:

```bash
python benchmarks.py --target-recall 0.95 --batch
```

Для принудительного вычисления эмбеддингов на CPU используйте `python prepare_embeddings.py --device cpu`. При необходимости пути задаются через `--data-dir` и `--output-dir`; список аргументов доступен с `--help`.

## Как читать результаты

Recall@10 — доля найденных соседей из точной десятки Flat. Accuracy@1 — точность интента по первому соседу. У Flat Recall равен 1.

Настройки выбираются на validation по минимальному p95 при Recall ≥ 0,90, проверяются на test. Недостигнутый порог отмечен `passed_on_valid=False`.

- `setting` — параметр обхода; у Flat — 0.
- `p50_ms`, `p95_ms` — задержка поиска; `qps` — число последовательных вызовов в секунду.
- `index_MiB` — размер индекса, для rerank — вместе с исходными векторами; не RAM процесса.
- `build_s` — время обучения и добавления векторов.
- `speedup_p95` — p95 Flat / p95 выбранной конфигурации.

Замеры выполняются после прогрева, при batch 1 и одном потоке FAISS. Энкодер и сеть исключены. Batch-опыт отдельно показывает среднее время на запрос.

При `nprobe = nlist` IVFFlat становится точным, а IVF-PQ сохраняет ошибку сжатия. Rerank уточняет порядок только внутри найденных 100 кандидатов.

Сравнивайте скорость при близком Recall. Подбор по test требует новой итоговой выборки.

## Материалы

Документация: [FAISS](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes), [Annoy](https://github.com/spotify/annoy), [ANN Benchmarks](https://github.com/erikbern/ann-benchmarks).
