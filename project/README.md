# Поиск похожих новостей

Клиент принимает заголовок, кодирует его в вектор и отправляет в Triton по HTTP. Модель на Python backend загружает индекс FAISS при старте и возвращает пять ID в порядке близости. По ID клиент показывает статьи из каталога.

Каталог состоит из первых 100 000 разных описаний из `pair/train` набора AG News, ревизия `e8a1e3d19a3c0c6da937ceaebc94a120b5003b9d`. ID идут с нуля в порядке отбора. Кодировщик `all-MiniLM-L6-v2` закреплён на ревизии `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Индекс хранит векторы описаний по 384 числа. Я нормализую векторы каталога и запроса до единичной длины, поэтому скалярное произведение в `IndexFlatIP` равно косинусной близости. [Датасет](https://huggingface.co/datasets/sentence-transformers/agnews) · [Модель](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

## Запуск

Команды выполняются из папки `project` на Mac с Apple Silicon и запущенным Docker Desktop. Для проверки использовал Python 3.13.15, Docker 29.10.1 и Triton 2.75.0.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install \
  datasets==5.2.0 sentence-transformers==6.3.0 torch==2.15.0 \
  transformers==5.27.1 numpy==2.5.5 huggingface-hub==2.7.0 \
  faiss-cpu==1.16.1 distro==1.9.0 requests==2.34.2

.venv/bin/python prepare_data.py
test "$(wc -l < catalog.jsonl)" -eq 100000 &&
OMP_NUM_THREADS=1 .venv/bin/python build_index.py
```

Если `prepare_data.py` зависнет на повторном запросе к Hugging Face после строки `catalog.jsonl: 100000 статей`, нажмите Ctrl+C и выполните проверку числа строк и сборку индекса.

Для первого запуска соберите CPU-образ Triton. Если образ `mlops-triton-faiss:2.75.0` уже есть, переходите к запуску контейнера.

```bash
project_dir="$PWD"
triton_build=$(mktemp -d /tmp/triton-build.XXXXXX) &&
git clone --depth 1 --branch v2.75.0 \
  https://github.com/triton-inference-server/server.git "$triton_build/server" &&
(
  cd "$triton_build/server" &&
  "$project_dir/.venv/bin/python" build.py \
    --target-platform=linux --target-machine=aarch64 \
    --backend=python --endpoint=http \
    --build-parallel=2 --no-container-interactive
) &&
docker build --pull=false -t mlops-triton-faiss:2.75.0 - <<'DOCKERFILE'
FROM tritonserver:latest
RUN python3 -m pip install --no-cache-dir --only-binary=:all: faiss-cpu==1.16.1
DOCKERFILE
```

```bash
docker run -d --name mlops-faiss-search --pull=never \
  -p 127.0.0.1:8500:8000 -e OMP_NUM_THREADS=1 \
  --mount "type=bind,source=$PWD/model_repository,target=/models,readonly" \
  --mount "type=bind,source=$PWD/catalog.faiss,target=/catalog.faiss,readonly" \
  mlops-triton-faiss:2.75.0 \
  tritonserver --model-repository=/models --disable-auto-complete-config
```

## Проверки

После запуска сервера выполните команды. Модель клиента уже будет в кэше после сборки индекса.

```bash
curl -fsS -o /dev/null http://127.0.0.1:8500/v2/models/faiss_search/ready
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 .venv/bin/python check_self.py
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 .venv/bin/python check_hit5.py

.venv/bin/python -c 'import json; print(json.dumps({"inputs":[{"name":"EMBEDDING","datatype":"FP32","shape":[383],"data":[0.0]*383}]}))' |
  curl -sS -o /dev/null -w '%{http_code}\n' -H 'Content-Type: application/json' \
    --data-binary @- http://127.0.0.1:8500/v2/models/faiss_search/infer
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 .venv/bin/python query.py \
  'Helicopter Crashes in Colombian Drug War, Kills 20'
```

- **Самопоиск — 10/10.** Каждая статья вернулась первой по своему описанию. Из выборки исключил 730 статей, чьи описания совпали после нормализации пробелов. Например, у `14592` и `59888` получился одинаковый эмбеддинг.
- **Hit@5 — 7/10 (0,70).** Ожидаемые ID записаны до прогона в [hit5_queries.jsonl](hit5_queries.jsonl). Все ответы и разбор запроса про кокусы Айовы есть в [отчёте](hit5_report.md).
- **Проверка формата.** Вектор из 383 чисел получил HTTP `400`. Следующий запрос с вектором `FP32[384]` вернул пять ID типа `INT64`.

На запрос `Helicopter Crashes in Colombian Drug War, Kills 20` Triton вернул `[0, 26731, 60897, 58237, 8163]`.

| ID | О чём статья |
| --- | --- |
| 0 | Вертолёт разбился в Колумбии во время операции по борьбе с наркотиками. Погибли 20 военных. |
| 26731 | Другая версия текста про ту же катастрофу в Колумбии. |
| 60897 | При крушении вертолёта в горах Афганистана погибли 16 человек. |
| 58237 | Вертолёт коалиции в Афганистане разбился после сообщения об отказе двигателя. |
| 8163 | Венесуэльский военный самолёт разбился при подходе к базе. Погибли 25 человек. |

На 100 000 эмбеддингов ушло 177,9 с. Индекс занял 154,4 МБ, каталог — 27,7 МБ, Docker-образ — 2,29 ГБ. После загрузки индекса контейнер Triton занимал 184,8 МиБ оперативной памяти.
