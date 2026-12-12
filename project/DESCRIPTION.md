# Описание выполненной работы

Каталог — 100 000 описаний статей AG News. Один ID — одна статья. Запрос — заголовок; сервис возвращает пять ID ближайших описаний.

## Данные

Источник: `sentence-transformers/agnews`, конфигурация `pair`, сплит `train`, ревизия `e8a1e3d19a3c0c6da937ceaebc94a120b5003b9d`.

Отбор: первые 100 000 непустых описаний, уникальных после Unicode NFKC, обрезки краёв и схлопывания пробелов. Порядок источника сохраняется. ID — целые числа `0…99999` в порядке отбора. Повторный запуск с той же ревизией даёт те же объекты и те же ID.

Близкие тексты с разным написанием пробелов остаются разными объектами: точное совпадение ключа их не удаляет. Для проверки «объект находит сам себя» взяты ID `0…9`: у каждого первый ответ однозначный.

## Модель и предобработка

Модель: `sentence-transformers/all-MiniLM-L6-v2`, ревизия `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.

Текст кодируется этой моделью на CPU. `max_seq_length = 256`. Эмбеддинги приводятся к единичной L2-норме (`normalize_embeddings=True`). Размерность вектора — 384. Та же функция кодирования используется при сборке индекса и в клиенте. У 431 описания длина превысила 256 токенов, они усечены.

Посчитано 100 000 эмбеддингов.

## Индекс

Мера близости — косинусная. Векторы каталога и запроса имеют единичную длину, поэтому косинус равен скалярному произведению. Индекс: `IndexIDMap2(IndexFlatIP)`, точный поиск.

В индексе 100 000 векторов размерности 384 и 100 000 уникальных ID. Текст по ID открывается из `artifacts/catalog.parquet` (поля `object_id`, `source_row`, `title`, `description`).

Контрольные суммы полного запуска (`artifacts/manifest.json`):

| Файл | Байты | SHA-256 |
|---|---:|---|
| `catalog.parquet` | 18 544 529 | `077b8ea7ff12c582ac2028d504505cda2249c5d94b6524d012cc3e12ae36647d` |
| `embeddings.npy` | 153 600 128 | `7a79ae21cb590597be1bb26829c8d1f8ff5676db424c7e169c10ea6cb0752ecb` |
| `index.faiss` | 154 400 090 | `92c6165e0c55f4ddcb23554154b20cdde6a90275701c590561442062861f4830` |

Индекс в Git не хранится. Его собирает `python -m src.build_index`.

## Сервис

В каталоге Triton одна модель `similarity_search` на Python backend (`KIND_CPU`). При старте она читает готовый `index.faiss` и дальше отвечает из памяти, без пересчёта эмбеддингов.

Контракт: вход `EMBEDDING` `FP32[384]`, выход `NEIGHBOR_IDS` `INT64[5]`. Первый ID — ближайший объект. Запрос размерности 383 сервер отклоняет; следующий корректный запрос выполняется. Для объекта 0 после ошибки первым снова вернулся ID 0.

## Команды

Из каталога `mlops/project`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.data_pipeline --count 100000 --output-dir artifacts
python -m src.build_index --artifact-dir artifacts --batch-size 64
docker compose up --build
```

В другом терминале, при запущенном сервере:

```powershell
$env:RUN_TRITON_TESTS = "1"
python -m pytest -q
python -m src.evaluate --artifact-dir artifacts
python -m src.client --text "Helicopter Crashes in Colombian Drug War, Kills 20" --artifact-dir artifacts
```

`pytest` без `RUN_TRITON_TESTS=1` выполняет проверки отбора и артефактов и пропускает тесты живого сервера.

## Версии, память и диск

Клиент и сборка индекса, `requirements.txt`:

- `datasets==2.21.0`
- `faiss-cpu==1.8.0.post1`
- `numpy==1.26.4`
- `pyarrow==17.0.0`
- `pytest==8.3.2`
- `sentence-transformers==3.0.1`
- `torch==2.4.0`
- `tritonclient[http]==2.49.0`

Образ Triton: `nvcr.io/nvidia/tritonserver:24.08-py3`. В образ ставятся `faiss-cpu==1.8.0.post1` и `numpy==1.26.4` (`requirements-server.txt`).

Полный запуск:

- подготовка каталога — 6,262 с;
- эмбеддинги и индекс — 1210,361 с, партиями по 64;
- процесс эмбеддингов — около 828 МиБ RAM;
- Triton с загруженным индексом — около 196 МиБ RAM;
- три основных артефакта — 326 544 747 байт (311,4 МиБ);
- образ Docker — около 8,56 ГиБ.

## Проверка 1. Известный объект находит сам себя

Десять описаний (ID `0…9`) заново закодированы клиентом и отправлены в Triton. Для каждого первый ID совпал с ID исходного объекта. Все пять ID есть в каталоге.

| Ожидаемый ID | Ответ сервера |
|---:|---|
| 0 | 0, 26706, 28451, 58118, 60763 |
| 1 | 1, 31194, 43353, 16613, 49616 |
| 2 | 2, 147, 7267, 97984, 87000 |
| 3 | 3, 37257, 21233, 52040, 55970 |
| 4 | 4, 33427, 64367, 20466, 75576 |
| 5 | 5, 90910, 33617, 91225, 77000 |
| 6 | 6, 92490, 8136, 64281, 22795 |
| 7 | 7, 48401, 21827, 20120, 80254 |
| 8 | 8, 4448, 30057, 52962, 17923 |
| 9 | 9, 3828, 18899, 75507, 996 |

Результат: 10 из 10.

## Проверка 2. Новый запрос

Десять заголовков не входят в индекс: в индексе лежат описания. Ожидаемый ID записан до поиска в `artifacts/evaluation_queries.json`: это ID той же строки AG News. Попадание — ожидаемый ID среди пяти ответов.

Hit@5 = 7/10 = 0,70.

| Запрос | Ожидаемый ID | Ответ сервера | Попадание |
|---|---:|---|---|
| Helicopter Crashes in Colombian Drug War, Kills 20 | 0 | 0, 26706, 60763, 58118, 8163 | да |
| Police Use Taser on Python to Free Man | 1 | 1, 43353, 31194, 2063, 64528 | да |
| Zidane apologizes for head butt | 2 | 2, 57326, 97984, 62096, 62372 | да |
| Iraqi PM Says Sticking to January Election Plan | 3 | 36884, 39101, 52040, 36837, 2723 | нет |
| Ga. Crematory Operator to Plead Guilty | 4 | 75576, 33427, 74158, 82890, 1967 | нет |
| Long-driving Kuehne finally breaks out of 2004 slump | 5 | 712, 76614, 41162, 70209, 96085 | нет |
| Sony will delay EU debut of PlayStation 3 | 6 | 6, 92490, 8136, 59113, 64281 | да |
| Crooner Frankie Laine dies at 93 | 7 | 48401, 7, 86692, 51115, 3140 | да |
| Bush Now Saying 'We Will Win' Terror War | 8 | 30057, 8, 17923, 4448, 52962 | да |
| Spain crowns Argentine chef tapas king | 9 | 9, 3828, 72663, 35336, 45980 | да |

Три промаха — короткие заголовки с именами. Индекс сравнивает тексты по косинусу эмбеддингов. Ожидаемые ID после поиска не менялись.

## Пример ответа

Запрос: `Helicopter Crashes in Colombian Drug War, Kills 20`.

Ответ сервера: `0, 26706, 60763, 58118, 8163`.

| ID | Текст |
|---:|---|
| 0 | BOGOTA, Colombia  - A U.S.-made helicopter on an  anti-drugs mission crashed in the Colombian jungle on Thursday,  killing all 20 Colombian soldiers aboard, the army said. |
| 26706 | BOGOTA, Colombia  - A U.S.-made helicopter on ananti-drugs mission crashed in the Colombian jungle on Thursday,killing all 20 Colombian soldiers aboard, the army said. |
| 60763 | A helicopter crashed in the mountains of eastern Afghanistan, killing all 16 people on board, including at least two American civilians, officials said Thursday. |
| 58118 | A helicopter from the U.S.-led coalition force in Afghanistan crashed on Sunday after reporting engine failure, the coalition said, but it did not say if there were any casualties. |
| 8163 | A Venezuelan military plane crashed yesterday afternoon as it approached its base in the central industrial state of Aragua, killing all 25 on board, Union Radio reported. |

Ожидаемая статья (ID 0) стоит первой. ID 26706 — та же новость с другими пробелами: дедупликация по точному нормализованному тексту её не убрала. Остальные три результата — другие крушения вертолётов.
