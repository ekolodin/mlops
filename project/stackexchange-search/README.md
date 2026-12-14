# Поиск похожих вопросов Stack Exchange

Итоговый проект курса: сервис ищет по каталогу из **100 000 заголовков вопросов Stack Exchange** пять самых похожих.

**Кто пользуется.** Человек собирается задать вопрос на Stack Exchange и пишет его заголовок. Сервис показывает пять уже заданных вопросов с близким смыслом, чтобы найти ответ до публикации и не плодить дубликаты. Модератор может так же искать вопрос, дубликатом которого является новый.

**Один ID — один уникальный заголовок вопроса** (без учёта регистра). ID — целое число от 0 до 99 999.

Как устроен поиск:

```text
текст ──► client.py: normalize_text → all-MiniLM-L6-v2 → L2-норма ──► EMBEDDING FP32[384]
                                                                            │ HTTP
                                    Triton 25.08: модель faiss_search (Python backend)
                                    индекс FAISS IndexFlatIP загружен при старте
                                                                            │
текст по ID ◄── artifacts/catalog.parquet ◄── NEIGHBOR_IDS INT64[5] (+ SCORES FP32[5])
```

Эмбеддинг считает клиент, сервер получает только вектор. Поиск точный, на CPU.

## Состав

| Файл | Что делает |
|---|---|
| [common.py](common.py) | Константы (датасет, модель, ревизии, пути), предобработка `normalize_text`, кодировщик `Encoder`, чтение каталога |
| [prepare_data.py](prepare_data.py) | Отбирает 100 000 заголовков, присваивает ID, готовит 50 запросов для Hit@5; `--check` повторяет отбор и сравнивает |
| [build_index.py](build_index.py) | Считает эмбеддинги партиями, строит и сохраняет индекс FAISS, печатает число векторов, размерность и число ID |
| [model_repository/faiss_search/](model_repository/faiss_search/) | Единственная модель Triton: [config.pbtxt](model_repository/faiss_search/config.pbtxt) и [1/model.py](model_repository/faiss_search/1/model.py) |
| [Dockerfile](Dockerfile), [compose.yaml](compose.yaml) | Образ Triton с `faiss-cpu`; индекс подключается томом только для чтения |
| [client.py](client.py) | Клиент: кодирует текст и запрашивает Triton; `--compare-local` сверяет ответ с локальным FAISS |
| [evaluate.py](evaluate.py) | Проверка 2: Hit@5 по [eval/queries.json](eval/queries.json), результат в [eval/results.json](eval/results.json) |
| [eval/explanations.json](eval/explanations.json) | Пояснение к каждому из 50 запросов: почему ожидаемые ID ему подходят |
| [tests/](tests/) | pytest: данные, индекс, контракт сервиса, проверка 1 |

Артефакты (`artifacts/`) в git не хранятся: их воспроизводят `prepare_data.py` и `build_index.py`.

## Версии

| Компонент | Версия |
|---|---|
| Данные | [sentence-transformers/stackexchange-duplicates](https://huggingface.co/datasets/sentence-transformers/stackexchange-duplicates), подмножество `title-title-pair`, split `train`, ревизия `1c9657aec12d9e101667bb9593efcc623c4a68ff` |
| Модель | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), ревизия `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, размерность 384 |
| Triton | `nvcr.io/nvidia/tritonserver:25.08-py3` (Triton 2.60.0, Python 3.12.3), digest `sha256:f836551575df7c9fb71144073845c6b3911de57db91a8c95e0687a4d2ac9f7a5`; в образ добавлены `faiss-cpu==1.12.0`, `numpy==2.2.6` |
| Python клиента | 3.12, зависимости закреплены в [pyproject.toml](pyproject.toml) и [uv.lock](uv.lock): `torch==2.8.0+cpu`, `sentence-transformers==5.1.1`, `transformers==4.57.0`, `faiss-cpu==1.12.0`, `datasets==4.1.1`, `tritonclient[http]==2.60.0`, `pytest==8.4.2` |
| Инструменты | uv 0.8.22, Docker 28.4.0, Docker Compose 2.39.4 |

Проверялось на WSL2 Ubuntu 22.04 (AMD Ryzen 9 6900HS, 16 потоков, 15 ГБ ОЗУ) с Docker Desktop. GPU не используется.

## Запуск

Все команды выполняются из папки `project/stackexchange-search`.

```bash
# 1. Окружение (torch ставится в CPU-сборке из индекса PyTorch)
uv sync

# 2. Данные: 100 000 заголовков, ID и запросы для Hit@5 (~30 с, скачивает ~360 МБ датасета)
uv run python prepare_data.py
uv run python prepare_data.py --check     # повторный отбор совпадает с сохранённым

# 3. Индекс: эмбеддинги 100 000 заголовков и FAISS (~8 мин на 16 потоках CPU)
uv run python build_index.py

# 4. Сервер Triton с готовым индексом
docker compose up -d --build --wait
docker compose logs triton | grep faiss_search

# 5. Тесты и проверки
uv run pytest -v
uv run python evaluate.py
uv run python client.py "How do I compare strings in Java?"
uv run python client.py --id 417 --compare-local

docker compose down
```

Если проект лежит на диске Windows (`/mnt/c/...`), а команды запускаются из WSL, держите окружение в файловой системе Linux: `export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/stackexchange-search`. Иначе импорт torch через `/mnt/c` занимает больше минуты.

**Проверка в чистом окружении.** Я прошёл эти команды в копии проекта без `artifacts/`, с новым окружением `uv` и пустым кэшем Hugging Face. Результаты совпали с основным запуском: `prepare_data.py --check` подтвердил тот же каталог (SHA-256 `4de3cc94…`), `eval/queries.json` вышел побайтно тем же, SHA-256 индекса тот же (`6a54c8eb…`), все тесты прошли, Hit@5 = 0,58.

**Прототип на 1 000 объектах.** Индекс собирается в отдельную папку, Triton подключает её через переменную `ARTIFACTS_DIR`:

```bash
uv run python build_index.py --limit 1000 --out-dir artifacts-proto
ARTIFACTS_DIR=artifacts-proto docker compose up -d --wait
ARTIFACTS_DIR=artifacts-proto uv run python client.py --id 417 --compare-local
```

**Готовый индекс вместо сборки.** Индекс детерминирован: при повторной сборке получается тот же файл. Контрольные суммы для сверки:

| Файл | SHA-256 |
|---|---|
| `artifacts/index.faiss` (154 400 090 байт, 147,2 МиБ) | `6a54c8eb84ce4abbd03d4ed187bf6372b38e86204388bbc5e2fd27960db1b78c` |
| содержимое каталога (строки `id\ttitle\n`, см. `catalog_digest`) | `4de3cc94fa39f35285e28df2128c143eff2d6d74bf77d870d18dca02a027008f` |
| прототип `artifacts-proto/index.faiss` (1 000 векторов) | `667b314a11b4b15cb27518405d43d1d61064874bf373f9cc02c6618abbf45731` |

## Данные

Правило отбора записано в docstring [prepare_data.py](prepare_data.py) и в `artifacts/manifest.json`. Кратко:

1. В `title-title-pair` 304 525 пар заголовков, отмеченных на Stack Exchange как дубликаты. Заголовки нормализуются: пробелы схлопываются.
2. Ключ уникальности — заголовок без учёта регистра. Модель uncased, поэтому варианты, отличающиеся только регистром (таких 79), дали бы одинаковые векторы. Заголовок из нескольких пар попадает в каталог один раз. Всего уникальных заголовков 453 283.
3. Случайный сид не нужен: порядок задаёт SHA-256 ключа, и он не зависит от порядка строк в датасете.
4. Сначала откладываются 50 пар «запрос → цель» для Hit@5. Запросы в каталог не входят, цели входят обязательно. Пары, где обе стороны совпадают (469 штук), пропускаются.
5. Каталог — это 50 целей и первые по SHA-256 заголовки, всего 100 000. ID — позиция в каталоге, упорядоченном по SHA-256 от `"id\x1f" + ключ`.

Повторный запуск `prepare_data.py --check` и тест `test_selection_is_reproducible` отбирают каталог заново и сравнивают контрольную сумму и запросы.

## Модель, эмбеддинги и мера близости

- **Модель:** `all-MiniLM-L6-v2` на ревизии `1110a243…`, считается на CPU через `sentence-transformers`.
- **Предобработка:** `normalize_text`, затем токенизатор модели (lowercase, WordPiece, обрезка до 256 токенов), mean pooling и L2-нормализация. Одна и та же функция `Encoder.encode` используется в `build_index.py` и в клиенте.
- **Размерность:** 384, `float32`. Нормы всех векторов каталога лежат в диапазоне [0,99999982; 1,00000012].
- **Мера близости — косинусная.** Векторы каталога и запроса имеют единичную длину, поэтому скалярное произведение в `IndexFlatIP` равно косинусу. Модель обучалась с косинусной близостью, и её эмбеддинги принято сравнивать именно так. Длина вектора смысла не несёт. Сервер на всякий случай нормирует входной вектор ещё раз; для уже нормированного вектора это ничего не меняет.
- **Индекс:** `IndexIDMap2(IndexFlatIP(384))`, точный поиск полным перебором. FAISS хранит ID каталога и возвращает их напрямую. Рядом с индексом лежит `artifacts/catalog.parquet` (ID → заголовок) и `artifacts/index_meta.json` с моделью, ревизией, предобработкой, размером и SHA-256.

Вывод `build_index.py` на полном каталоге:

```text
Векторов в индексе: 100000
Размерность: 384
Уникальных ID: 100000
Размер индекса: 147.2 МиБ
SHA-256 индекса: 6a54c8eb84ce4abbd03d4ed187bf6372b38e86204388bbc5e2fd27960db1b78c
Время кодирования и добавления: 414.0 с
Неоднозначных для поиска самого себя ID: 2
```

## Сервис Triton

В репозитории моделей одна модель — `faiss_search` на Python backend. В `initialize` она один раз читает `/artifacts/index.faiss`: 100 000 векторов загружаются примерно за 0,7 с. Дальше индекс используется для всех запросов. Эмбеддинги на сервере не пересчитываются: после перезапуска контейнера в логе снова видна только загрузка готового файла.

```text
I1214 11:00:45.153834 1 model.py:40] "faiss_search: загружен /artifacts/index.faiss: 100000 векторов, размерность 384, за 0.68 с"
| faiss_search | 1       | READY  |
```

Контракт:

| | Имя | Тип | Форма |
|---|---|---|---|
| Вход | `EMBEDDING` | `FP32` | `[384]` |
| Выход | `NEIGHBOR_IDS` | `INT64` | `[5]`, первым идёт ближайший |
| Выход (необязательный) | `SCORES` | `FP32` | `[5]`, косинус для каждого ID |

Ошибочный вход: вектор другой размерности Triton отклоняет ещё до бэкенда.

```text
$ curl -s -X POST localhost:8000/v2/models/faiss_search/infer -d '{"inputs":[{"name":"EMBEDDING","shape":[3],"datatype":"FP32","data":[1,2,3]}]}'
{"error":"[request id: <id_unknown>] unexpected shape for input 'EMBEDDING' for model 'faiss_search'. Expected [384], got [3]. "}
```

`NaN` и нулевой вектор отклоняет сам `model.py` с ошибкой `INVALID_ARG`. Тест `test_bad_vector_rejected_then_next_request_works` для каждого неверного входа (383, 385, `[2, 384]`, `NaN`, нули) проверяет ошибку, а затем успешный следующий запрос.

## Проверка 1: известный объект находит сам себя

[tests/test_self_retrieval.py](tests/test_self_retrieval.py) берёт 12 ID из разных частей диапазона: `0, 1, 417, 1234, 9999, 20240, 31337, 42000, 55555, 67890, 77777, 99999`. Для каждого тест читает заголовок из каталога, заново кодирует его, отправляет вектор в запущенный Triton и проверяет три условия: все 5 ID есть в каталоге, первым идёт исходный ID, его близость строго больше, чем у второго соседа.

**Как обработаны дубли.** Одинаковые с точностью до регистра заголовки объединены ещё при отборе. `build_index.py` дополнительно ищет в индексе объекты, у которых второй сосед находится на том же расстоянии, что и первый. Таких ID нашлось два:

| ID | Заголовок | Косинус между ними |
|---|---|---|
| 11761 | Difference between ⊨ and ⊢ | 1,0 |
| 65561 | Difference between ∀x∃y and ∃y∀x | 1,0 |

Логических символов нет в словаре модели, и токенизатор превращает их в `[UNK]`. Оба заголовка становятся «Difference between [UNK] and [UNK]» с одинаковым эмбеддингом. Порядок первого места между ними не определён, поэтому эти ID записаны в `index_meta.json` (`ambiguous_self_ids`) и в тест не берутся. Это проверяет `test_self_ids_are_unambiguous`.

Результат на полном каталоге: **12 из 12** ID вернулись первыми (`uv run pytest tests/test_self_retrieval.py -v`). Весь набор тестов: **29 passed**.

## Проверка 2: Hit@5 по новым запросам

Запросы и ожидаемые ID записал `prepare_data.py` в [eval/queries.json](eval/queries.json) **до** запуска поиска. Запросы взяты из 50 пар дубликатов: вторая сторона пары подаётся запросом, а сам запрос не входит в каталог ни в каком регистре (это проверяет `test_queries_are_new_and_expected_ids_exist`).

**Почему эти ID подходят.** Ожидаемые ID — все заголовки каталога, которые образуют с запросом пару в датасете, то есть вопросы, закрытые модераторами как дубликаты друг друга. Обычно такой ID один, у «хабов» их больше: например, «How do I return the response from an asynchronous call?» связан с 57 заголовками каталога.

Для каждого запроса в [eval/explanations.json](eval/explanations.json) по смыслу объяснено, почему ожидаемый заголовок отвечает на тот же вопрос. ID выбраны скриптом до поиска. Пояснения я написал вручную позже, только по текстам запроса и ожидаемых заголовков, без опоры на ответы сервиса. Тест `test_every_query_has_explanation` проверяет, что пояснения есть для всех запросов и относятся к тем же текстам и ID. Несколько примеров:

| Запрос | Ожидаемый ID и заголовок | Почему подходит |
|---|---|---|
| q05: How many stickers do I need to complete my FIFA Panini album? | 18444: How many times I need to draw k items from a list of n items to get a probability P that each item is selected at least once? | Обе формулировки — задача о собирателе купонов |
| q10: How can I to save Apps state after it is garbage collected? | 24958: How to save an activity state using save instance state? | Android уничтожает Activity, состояние сохраняется через `onSaveInstanceState` — это канонический вопрос |
| q25: C++ template undefined reference in header file | 59430: Why can templates only be implemented in the header file? | «Undefined reference» у шаблона, определённого в `.cpp`, — прямое следствие правила из цели |
| q29: Very slow boot up Ubuntu 18.04 | 91849: What are the dev-loop services that started on boot? | Сервисы `dev-loop` — loop-устройства snap-пакетов, известная причина медленной загрузки 18.04 |
| q50: Create the interior of an external scan | 65194: How do I make a plane have thickness? | Скан — поверхность без толщины; сплошное тело получается, если придать ей толщину (Solidify в Blender) |

Считаются две метрики:

| Метрика | Значение |
|---|---|
| **Hit@5** (хотя бы один ожидаемый ID в пятёрке) | **29 / 50 = 0,58** |
| Hit@5 только по основной цели пары | 24 / 50 = 0,48 |
| Hit@1 | 17 / 50 = 0,34 |

Полная таблица по запросам — `uv run python evaluate.py`, ответы с текстами — в [eval/results.json](eval/results.json).

### Разбор ответа: q15

Запрос: **«Should the noun after "any" be singular or plural?»** Ожидаемые ID 18830 и 40577 (с ними запрос образует пары дубликатов).

| # | ID | cos | Заголовок | |
|---|---|---|---|---|
| 1 | 67652 | 0,950 | Plural or singular? After the word "any" | |
| 2 | 44147 | 0,901 | Do we use singular or plural countable noun with word "Any"? | |
| 3 | 40577 | 0,867 | Are we to use any with plurals or singulars? | ожидался |
| 4 | 78644 | 0,809 | Do we use 'any' with a countable noun? | |
| 5 | 18830 | 0,750 | When ANY is modified by a prepositional phrase that is plural, is the verb singular or plural? | основная цель |

Hit засчитан с рангом 3, но поиск сработал лучше, чем показывает метрика. Места 1, 2 и 4 по смыслу — тот же вопрос (единственное или множественное число после *any*), просто в датасете нет пары, связывающей их с запросом. Основная цель 18830 оказалась на 5-м месте, хотя по смыслу она *уже* запроса: там речь о согласовании глагола, а не существительного. Модель правильно поставила её ниже.

### Трудные примеры: почему Hit@5 занижен

- **Неполная разметка.** q01 «How to download and install a .deb file» → первым найдено «How do I install a .deb file via the command line?» (cos 0,88). Это очевидный дубликат, но в датасете запрос связан только с «How to install the any downloaded software packages via teminal». Так же q29 «Very slow boot up Ubuntu 18.04» → «Ubuntu 18.04 very slow in boot» (0,965), а ожидался «What are the dev-loop services that started on boot?». Разметка Stack Exchange отмечает только ту пару, которую выбрал модератор. Поэтому Hit@5 здесь — нижняя оценка качества.
- **Порядок слов.** q37 «How to install Ubuntu on VirtualBox?» → первым идёт «How to install Virtual box on Ubuntu» (0,867), то есть обратная задача. Mean pooling почти не учитывает, что на что устанавливается.
- **Формулы.** q04 (LaTeX с β) и q19 (`$[0,1]$`) проигрывают: в формулах много `[UNK]` и мало слов.

**Ограничение: утечка через обучение модели.** В [карточке](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2#training-data) `all-MiniLM-L6-v2` среди обучающих данных указаны «Stack Exchange Duplicate questions (titles), 304,525» — это те же пары, что и в нашем `title-title-pair`. Модель видела пары запрос–цель при обучении, поэтому Hit@5 на совсем новых вопросах может оказаться ниже. Обучение модели в проект не входит. Для честной оценки понадобились бы вопросы, заданные после даты сбора датасета, или модель, не обучавшаяся на Stack Exchange.

## Пример сетевого ответа

```bash
uv run python client.py 'Should the noun after "any" be singular or plural?' --json
```

Тело ответа Triton (HTTP/JSON):

```json
{"model_name": "faiss_search", "model_version": "1", "outputs": [
  {"name": "NEIGHBOR_IDS", "datatype": "INT64", "shape": [5], "data": [67652, 44147, 40577, 78644, 18830]},
  {"name": "SCORES", "datatype": "FP32", "shape": [5], "data": [0.9503, 0.9014, 0.8667, 0.8094, 0.7500]}]}
```

Расшифровка ID по `artifacts/catalog.parquet`:

| # | ID | cos | Заголовок |
|---|---|---|---|
| 1 | 67652 | 0,9503 | Plural or singular? After the word "any" |
| 2 | 44147 | 0,9014 | Do we use singular or plural countable noun with word "Any"? |
| 3 | 40577 | 0,8667 | Are we to use any with plurals or singulars? |
| 4 | 78644 | 0,8094 | Do we use 'any' with a countable noun? |
| 5 | 18830 | 0,7500 | When ANY is modified by a prepositional phrase that is plural, is the verb singular or plural? |

Сверка с локальным FAISS на том же векторе:

```text
$ uv run python client.py --id 417 --compare-local
Запрос (ID 417): Proof that CRF models and logistic models are convex functions
Ответ faiss_search: NEIGHBOR_IDS int64[5] = [417, 53089, 8908, 5639, 23841]
...
Локальный FAISS: [417, 53089, 8908, 5639, 23841]
ID совпадают: True; max |Δcos| = 0.00e+00
```

## Ресурсы при моём запуске

| Этап | Время | Пиковая ОЗУ | Диск |
|---|---|---|---|
| `prepare_data.py` | ~30 с | — | датасет в кэше HF: 363 МБ; `catalog.parquet` ~5 МБ |
| Прототип `build_index.py --limit 1000` | 12 с (10,3 с — модель и кодирование) | 1,0 ГБ | индекс 1,5 МиБ |
| `build_index.py`, 100 000 объектов | 471 с (414 с — кодирование) | 2,2 ГБ | индекс 147,2 МиБ, `artifacts/` 152 МБ; модель в кэше HF: 88 МБ |
| Triton с полным индексом | старт ~1 с, загрузка индекса 0,7 с | 188 МиБ (контейнер) | образ 7,5 ГБ |
| Клиент (`client.py`) | ~14 с, в основном импорт torch и загрузка модели | 0,6 ГБ | окружение `uv` 1,5 ГБ |

Прототип на 1 000 объектах дал оценку для полного каталога: размер индекса растёт линейно (1,5 МиБ × 100 ≈ 150 МиБ, вышло 147,2 МиБ), время кодирования тоже почти линейно (~4 мс на заголовок).
