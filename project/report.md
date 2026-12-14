# Поиск товаров по фотографиям

Пользователь подаёт фотографию товара и получает пять ближайших снимков из каталога. Один `image_id` соответствует одному снимку. Для оценки поиска того же товара с другого ракурса используем `product_id` из разметки Stanford Online Products.

## Подготовка Stanford Online Products

Используем архив `Stanford_Online_Products.zip` из релиза к статье CVPR 2016 и полную разметку `Ebay_info.txt`. SHA-256 архива зафиксирован в команде ниже. Архив доступен в разделе **Stanford Online Products dataset** репозитория `rksltnl/Deep-Metric-Learning-CVPR16` на GitHub.

Сохраните архив в `project/Stanford_Online_Products.zip` и выполните команды из корня репозитория. Если архив уже распакован в `project/data/Stanford_Online_Products`, команду `unzip` можно пропустить.

```bash
printf '%s\n' 'b04fa78210e69fab050ce73939550e1cd0f96890bdd98ec9fee732c3b756ef48  project/Stanford_Online_Products.zip' | sha256sum -c -
unzip project/Stanford_Online_Products.zip -d project/data
python3.13 -m venv project/.venv
project/.venv/bin/python -m pip install -r project/requirements-data.txt
project/.venv/bin/python project/prepare_catalog.py \
  --dataset-dir project/data/Stanford_Online_Products \
  --output project/artifacts/sop_catalog.csv
```

Скрипт читает `Ebay_info.txt` в порядке возрастания исходного `image_id` и декодирует каждый снимок в RGB. Точным дублем считается снимок с теми же размерами и байтами RGB-пикселей. Хеш SHA-256 вычисляем от ширины и высоты, записанных как два 32-битных целых числа в порядке big-endian, и байтов пикселей. Для каждого хеша остаётся минимальный `image_id`. При ошибке чтения снимка скрипт сообщает его путь и завершает работу.

В CSV `image_id` обозначает снимок, `product_id` соответствует полю `class_id` из исходной разметки, `category_id` — полю `super_class_id`. Колонка `path` содержит путь относительно корня распакованного датасета, а `rgb_sha256` — хеш для удаления дублей. CSV содержит все уникальные снимки-кандидаты.

Проверено на Python 3.13.5 с Pillow 11.1.0 и libjpeg-turbo 2.1.5. Все 120 053 фотографии декодировались, после удаления 2 030 точных дублей осталось 118 023 уникальных снимка.

## Каталоги и отложенные запросы

```bash
project/.venv/bin/python project/prepare_splits.py \
  --catalog project/artifacts/sop_catalog.csv \
  --output-dir project/artifacts/splits
```

В `project/artifacts/splits/prototype/` лежит каталог из 1 000 снимков, в `project/artifacts/splits/full/` — из 100 000 снимков. В каждой директории `catalog.csv` хранит снимки в порядке возрастания исходного `image_id`. В `queries.json` лежат 12 запросов, по одному на категорию. Для каждого сохранены путь к исходному снимку и `expected_ids` — все ID других фотографий того же `product_id` в соответствующем каталоге. Например, для запроса `5099` в полном каталоге ожидается снимок `5098`. Оба относятся к товару `713`.

Порядок отбора задаётся SHA-256 строки `sop-split-v1:<image_id>` с разрешением совпадений по `image_id`. Для каждой категории берём первые два разных товара с минимум двумя уникальными снимками. Первый товар используется для запроса полного каталога, второй — для запроса прототипа. У каждого из этих товаров первый снимок становится запросом, а второй обязательно попадает в соответствующий каталог. Все запросы исключаются из обоих каталогов. Товары из запросов полного каталога целиком исключаются из прототипа. Остальные места заполняются по тому же порядку отбора, а полный каталог включает все 1 000 снимков прототипа.

Зафиксированные до первого прогона поиска контрольные суммы файлов запросов:

```text
31063348040b76f7e4c10b397f4098e05ea4b6a51c174387b5de4e2ffdd864de  project/artifacts/splits/prototype/queries.json
7aa42a91cf6b047fdb8e92b61e5bfddcecce0eefc857395774246a4cd64c2dbc  project/artifacts/splits/full/queries.json
```

## Эмбеддинги фотографий

`ImageEmbedder` из `project/embeddings.py` предоставляет общий способ кодирования для сборщика индекса и клиента. Модель и предобработка загружаются из одной закреплённой ревизии `facebook/dinov2-small`, `ed25f3a31f01632728cabb09d1542f84ab7b0056`.

Каждый снимок открываем в RGB. Штатный процессор Pillow масштабирует короткую сторону до 256 пикселей с бикубической интерполяцией и обрезает центр до 224×224. Затем он переводит значения пикселей в диапазон `[0, 1]` и нормализует каналы со средними `[0.485, 0.456, 0.406]` и стандартными отклонениями `[0.229, 0.224, 0.225]`. Из последнего скрытого слоя берём токен `[CLS]` и делим вектор на его L2-норму. `embed(paths)` возвращает непрерывный массив NumPy `float32` формы `(число_снимков, 384)` в порядке входных путей. Для одного снимка используем `embed([path])[0]`. Скалярное произведение таких единичных векторов даёт косинусную близость.

Установка в окружение проекта на Linux с Python 3.13 и пример кодирования одного снимка из корня репозитория:

```bash
project/.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0+cpu'
project/.venv/bin/python -m pip install -r project/requirements-embeddings.txt
HF_HOME=project/artifacts/huggingface PYTHONPATH=project project/.venv/bin/python - <<'PY'
from embeddings import ImageEmbedder

path = 'project/data/Stanford_Online_Products/bicycle_final/381344860022_3.JPG'
vector = ImageEmbedder().embed([path])[0]
print(vector.shape, vector.dtype)
PY
```

При первом запуске скачиваются веса модели. При повторном запуске с тем же `HF_HOME` можно задать `HF_HUB_OFFLINE=1`, чтобы использовать локальный кэш.

Проверка на CPU с восемью снимками прототипа дала массив формы `(8, 384)` с типом `float32`. Максимальное отклонение L2-нормы от единицы составило `1.2e-7`. Векторы при одиночном и пакетном кодировании этих снимков совпали.

## Прототип на 1 000 снимках

Соберите индекс из каталога прототипа. Команды запускаются из корня репозитория после подготовки данных и установки зависимостей эмбеддера.

```bash
project/.venv/bin/python -m pip install -r project/requirements-search.txt

HF_HOME=project/artifacts/huggingface OMP_NUM_THREADS=4 \
  /usr/bin/time -f 'Wall: %e s | Peak RSS: %M KiB' \
  project/.venv/bin/python project/build_index.py \
  --dataset-dir project/data/Stanford_Online_Products \
  --catalog project/artifacts/splits/prototype/catalog.csv \
  --output project/artifacts/splits/prototype/catalog.faiss \
  --batch-size 16
```

`IndexFlatIP` вычисляет точное скалярное произведение, а `IndexIDMap2` возвращает исходные `image_id`. Таблица `catalog.csv` рядом с индексом связывает каждый ID с путём к фотографии и товаром. При запуске Triton одна модель `photo_search` на Python backend загружает готовый индекс. Клиент отправляет только `EMBEDDING` (`FP32[384]`) и получает `NEIGHBOR_IDS` (`INT64[5]`) в порядке близости.

```bash
docker build --tag sop-photo-search:25.08 project
docker run --detach --rm --name sop-photo-search-prototype \
  --publish 127.0.0.1:8511:8000 --shm-size=256m \
  --mount "type=bind,src=$PWD/project/model_repository,dst=/models,readonly" \
  --mount "type=bind,src=$PWD/project/artifacts/splits/prototype/catalog.faiss,dst=/index/catalog.faiss,readonly" \
  sop-photo-search:25.08 tritonserver --model-repository=/models \
  --disable-auto-complete-config --allow-grpc=false --allow-metrics=false

curl --silent --show-error --fail --retry 10 --retry-all-errors --retry-max-time 30 --max-time 3 \
  http://127.0.0.1:8511/v2/models/photo_search/ready
HF_HOME=project/artifacts/huggingface OMP_NUM_THREADS=4 \
  project/.venv/bin/python project/search_photo.py \
  project/data/Stanford_Online_Products/bicycle_final/381344860022_3.JPG \
  --dataset-dir project/data/Stanford_Online_Products \
  --catalog project/artifacts/splits/prototype/catalog.csv
```

Базовый образ по умолчанию — `nvcr.io/nvidia/tritonserver:25.08-py3` с Triton 2.60.0 и Python 3.12. Для контрольного запуска использован уже собранный из этой базы образ домашней работы `hw03-triton:latest` через `docker build --build-arg TRITON_BASE=hw03-triton:latest --tag sop-photo-search:25.08 project`. Сборщик и сервер используют FAISS 1.12.0.

На Ryzen 5 5500U с четырьмя потоками и партиями по 16 снимков сборка заняла 99,37 с, из них 96,13 с — кодирование и добавление в индекс. Пик RSS процесса сборки составил 645 МиБ. Индекс содержит 1 000 векторов размерности 384 с 1 000 уникальных ID и занимает 1 544 090 байт (1,47 МиБ). Во время проверки контейнер Triton занимал около 82 МиБ по `docker stats`. При той же скорости кодирование и индексация 100 000 снимков займут около 2 ч 40 мин, а файл индекса — около 147 МиБ.

Ответ для отложенного снимка `7851` — `[7096, 1408, 5883, 8001, 3189]`. Первый результат открывается по пути `bicycle_final/331600393314_3.JPG` относительно корня датасета. Ожидаемый снимок `7855` в пятёрку этого запроса не попал.

Для этого запроса и снимка `7855` из каталога сетевые ответы полностью совпали с локальным FAISS. Снимок `7855` нашёл сам себя первым. Triton вернул HTTP 400 для вектора длины 383 и принял следующий корректный запрос.

Остановить прототип можно командой `docker stop sop-photo-search-prototype`.

## Сборка полного индекса

Из корня репозитория запустите тот же сборщик с каталогом на 100 000 снимков. Ниже параметры для CPU Ryzen 5 5500U с шестью потоками, выбранные по короткому замеру на снимках полного каталога.

```bash
project/.venv/bin/python -m pip install -r project/requirements-search.txt

HF_HOME=project/artifacts/huggingface \
  /usr/bin/time -f 'Wall: %e s | Peak RSS: %M KiB' \
  project/.venv/bin/python -u project/build_index.py \
  --dataset-dir project/data/Stanford_Online_Products \
  --catalog project/artifacts/splits/full/catalog.csv \
  --output project/artifacts/splits/full/catalog.faiss \
  --batch-size 32 --checkpoint-every 1600 --threads 6
```

Флаг `--checkpoint-every` сохраняет обработанную часть индекса каждые 1 600 снимков. После прерывания повторите ту же команду. Сборщик проверит ID в контрольной точке и продолжит с первого ещё не обработанного снимка. Число вычислительных потоков PyTorch можно задать явно, например `--threads 8`, и продолжить с той же контрольной точки. Готовый `catalog.faiss` появится после сборки и сохранения всех 100 000 векторов.

Если у вас есть копия готового индекса из описанного ниже прогона, разместите её по пути `project/artifacts/splits/full/catalog.faiss` и проверьте контрольную сумму.

```bash
printf '%s\n' '336746d12f1588ed1a3630a518aff4d1084329ebb44658ab390ccfea55f69cd0  project/artifacts/splits/full/catalog.faiss' | sha256sum -c -
```

Если прототип всё ещё работает, остановите его командой `docker stop sop-photo-search-prototype`. Запустите Triton с полным каталогом из корня репозитория.

```bash
docker build --tag sop-photo-search:25.08 project
docker run --detach --rm --name sop-photo-search-full \
  --publish 127.0.0.1:8511:8000 --shm-size=256m \
  --mount "type=bind,src=$PWD/project/model_repository,dst=/models,readonly" \
  --mount "type=bind,src=$PWD/project/artifacts/splits/full/catalog.faiss,dst=/index/catalog.faiss,readonly" \
  sop-photo-search:25.08 tritonserver --model-repository=/models \
  --disable-auto-complete-config --allow-grpc=false --allow-metrics=false

curl --silent --show-error --fail --retry 10 --retry-all-errors --retry-max-time 30 --max-time 3 \
  http://127.0.0.1:8511/v2/models/photo_search/ready
```

Для поиска через клиент передайте `--catalog project/artifacts/splits/full/catalog.csv`. Остановить сервис можно командой `docker stop sop-photo-search-full`.

Полный индекс собран на Ryzen 5 5500U. Сборка началась с шести потоков и завершилась с восемью после возобновления с контрольной точки. Суммарное время запусков составило около 1 ч 44 мин, максимальный RSS процесса сборки — около 1,98 ГиБ. Индекс весит 154 400 090 байт (147,25 МиБ) и содержит 100 000 векторов размерности 384. Все 100 000 исходных ID совпадают с `catalog.csv`.

SHA-256 файла `catalog.faiss` — `336746d12f1588ed1a3630a518aff4d1084329ebb44658ab390ccfea55f69cd0`.

После переключения на готовый индекс Triton 2.60.0 занял около 252 МиБ по `docker stats`. По отложенному запросу `5099` сервер вернул `[5098, 5074, 831, 5075, 3284]`, включая ожидаемый снимок `5098` на первом месте. Снимок `5098` из каталога нашёл сам себя первым. Для обоих запросов порядок ID совпал с локальным FAISS.

### Сборка на другом компьютере с GPU

Перенесите актуальные файлы `project/`, распакованный датасет `project/data/Stanford_Online_Products/` и `catalog.csv` с `queries.json` из `project/artifacts/splits/full/`. По командам подготовки данных можно распаковать исходный ZIP и заново получить те же CSV и JSON. На втором компьютере создайте отдельное окружение Python.

Ниже пример для NVIDIA на Linux или WSL2 с драйвером, совместимым с CUDA 12.8. Для другой версии CUDA или AMD на Linux выберите подходящий пакет PyTorch 2.10.0.

```bash
python3.13 -m venv project/.venv
project/.venv/bin/python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
project/.venv/bin/python -m pip install -r project/requirements-embeddings.txt -r project/requirements-search.txt
project/.venv/bin/python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'

HF_HOME=project/artifacts/huggingface project/.venv/bin/python -u project/build_index.py \
  --dataset-dir project/data/Stanford_Online_Products \
  --catalog project/artifacts/splits/full/catalog.csv \
  --output project/artifacts/splits/full/catalog.faiss \
  --device cuda --batch-size 32 --checkpoint-every 1600
```

На GPU вычисляются эмбеддинги DINOv2 в `float32`. FAISS собирает индекс на CPU, поэтому готовый `catalog.faiss` можно перенести обратно и запустить Triton из того же образа. Сохранения CPU и GPU привязаны к своим параметрам сборки. Если CPU-сборка ещё идёт, скопируйте готовый GPU-индекс под отдельным именем, например `catalog.gpu.faiss`, и укажите его при запуске Triton.

## Проверки поиска на полном каталоге

Запустите Triton с полным индексом и выполните из корня репозитория:

```bash
HF_HOME=project/artifacts/huggingface OMP_NUM_THREADS=4 \
  project/.venv/bin/python project/evaluate_search.py \
  --dataset-dir project/data/Stanford_Online_Products \
  --catalog project/artifacts/splits/full/catalog.csv \
  --index project/artifacts/splits/full/catalog.faiss \
  --queries project/artifacts/splits/full/queries.json \
  > project/artifacts/splits/full/evaluation.json
```

**Известные снимки.** Все 12 снимков нашли себя на первом месте, все пять ID каждого ответа есть в каталоге. В каждой категории берём первый по `image_id` снимок, для которого локальный FAISS даёт однозначный результат. Исключаем кандидатов с разницей между двумя первыми оценками не больше `1e-6`. Точные RGB-дубли были удалены при подготовке каталога. В этом прогоне дополнительных исключений не потребовалось. Проверенные ID: `2`, `8314`, `20382`, `32453`, `42151`, `48148`, `58261`, `70791`, `84417`, `91848`, `100234`, `111342`.

**Контракт сервера.** На вектор `FP32[383]` получен HTTP 400 с сообщением `Expected [384], got [383]`. Следующий запрос с корректным `FP32[384]` вернул `INT64[5]` с ID `[2, 179, 576, 187, 10]`.

**Отложенные снимки.** Hit@5 составил **8/12 (66,7%)**. Для каждого запроса считаем попадание, если среди пяти ID есть хотя бы один заранее записанный ID другого снимка того же товара. Контрольная сумма `queries.json` совпала с зафиксированной до первого прогона поиска.

| ID запроса | Ожидаемые ID из `queries.json` | Пять ID из ответа Triton | Попадание |
|---:|---|---|---|
| 5099 | 5098 | 5098, 5074, 831, 5075, 3284 | Да |
| 19984 | 19985 | 10159, 9828, 9827, 11231, 18588 | Нет |
| 30443 | 30444, 30445, 30446, 30447, 30448, 30450 | 26575, 22833, 22829, 11577, 31022 | Нет |
| 41375 | 41370, 41371, 41372, 41373 | 41043, 36144, 36549, 35501, 38401 | Нет |
| 42175 | 42173, 42176, 42177, 42179, 42180, 42181, 42182, 42183 | 42182, 42173, 42177, 42183, 42176 | Да |
| 52258 | 52259, 52260, 52262 | 52260, 54362, 54364, 48725, 57939 | Да |
| 58335 | 58325, 58326, 58328, 58329, 58330, 58331, 58333 | 58326, 66863, 62812, 60610, 61406 | Да |
| 78629 | 78627, 78628, 78630, 78631, 78632, 78633, 78634 | 78630, 73004, 78631, 76573, 72575 | Да |
| 88541 | 88542 | 88542, 87299, 84856, 87253, 87090 | Да |
| 97477 | 97478, 97479, 97480, 97481 | 97758, 97479, 97759, 97480, 92152 | Да |
| 107744 | 107738, 107739, 107740, 107741, 107742, 107743, 107745, 107746, 107748 | 107742, 107743, 18419, 107758, 18418 | Да |
| 114155 | 114151, 114152, 114153, 114154 | 114520, 115929, 115927, 115928, 112327 | Нет |

### Разбор промаха для снимка 30443

```bash
HF_HOME=project/artifacts/huggingface OMP_NUM_THREADS=4 \
  project/.venv/bin/python project/search_photo.py \
  project/data/Stanford_Online_Products/chair_final/331293683348_0.JPG \
  --dataset-dir project/data/Stanford_Online_Products \
  --catalog project/artifacts/splits/full/catalog.csv \
  > project/artifacts/splits/full/client_example.json
```

Запрос `30443` показывает красный офисный стул рядом с чёрным столом. В первых трёх результатах видны стулья похожей формы рядом с тем же столом и на том же ковре. У них другая обивка и, по разметке, другие `product_id`. Ближайший снимок нужного товара, `30444`, показывает часть красного стула на белом фоне и оказался на 271-м месте в локальном FAISS. Косинусная близость составила 0,486 для этого снимка и 0,919 для первого результата. Совпадающие фон и композиция, вероятно, повлияли на результат сильнее, чем цвет стула. Локальный FAISS и Triton дали одинаковую первую пятёрку.

Пути в таблице указаны относительно `project/data/Stanford_Online_Products/`.

| Роль | ID снимка | ID товара | Файл | Что на фото |
|---|---:|---:|---|---|
| Запрос | 30443 | 4990 | `chair_final/331293683348_0.JPG` | Красный стул рядом с чёрным столом |
| Ожидаемый снимок | 30444 | 4990 | `chair_final/331293683348_1.JPG` | Часть красного стула на белом фоне |
| Место 1 | 26575 | 4293 | `chair_final/251728164811_5.JPG` | Фиолетовый стул у чёрного стола |
| Место 2 | 22833 | 3594 | `chair_final/161451946650_9.JPG` | Фиолетовый стул у чёрного стола с немного другого ракурса |
| Место 3 | 22829 | 3594 | `chair_final/161451946650_5.JPG` | Салатовый стул у того же стола |
| Место 4 | 11577 | 1744 | `cabinet_final/171869778035_2.JPG` | Офисный гарнитур с тёмным стулом |
| Место 5 | 31022 | 5099 | `chair_final/331396368728_0.JPG` | Чёрное кресло у рабочего стола |

Чтобы посмотреть запрос и все пять результатов рядом, соберите контактный лист из сохранённого ответа клиента. Он появится в `project/artifacts/splits/full/client_example.jpg`.

```bash
project/.venv/bin/python - <<'PY'
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

directory = Path("project/artifacts/splits/full")
response = json.loads((directory / "client_example.json").read_text())
photos = [("Query 30443", response["query"])]
photos.extend(
    (f"{rank}. ID {photo['image_id']}", photo["path"])
    for rank, photo in enumerate(response["matches"], start=1)
)
sheet = Image.new("RGB", (900, 520), "white")
draw = ImageDraw.Draw(sheet)
for position, (label, path) in enumerate(photos):
    x = position % 3 * 300
    y = position // 3 * 260
    with Image.open(path) as source:
        thumbnail = ImageOps.contain(source.convert("RGB"), (280, 220))
    sheet.paste(thumbnail, (x + (300 - thumbnail.width) // 2, y + 28))
    draw.text((x + 10, y + 8), label, fill="black")
sheet.save(directory / "client_example.jpg", quality=94)
PY
```

## Повторный запуск в чистом окружении

В отдельной копии проекта на Linux с Python 3.13.5 установили зависимости с нуля, скачали закреплённую ревизию модели и повторно распаковали проверенный архив Stanford Online Products. Каталоги и списки запросов обеих выборок совпали побайтно. Индекс прототипа заново собрали из 1 000 фотографий, и его файл также совпал побайтно. Для проверки полного поиска использовали готовый индекс с указанной выше контрольной суммой. Triton собрали напрямую из `nvcr.io/nvidia/tritonserver:25.08-py3`. В контейнере использовались Python 3.12.3, FAISS 1.12.0 и NumPy 1.26.4.

В повторном прогоне JSON с результатами совпал побайтно. Все 12 известных снимков нашлись первыми, Hit@5 составил 8/12, некорректный запрос вернул HTTP 400, а следующий корректный запрос прошёл. Вызов клиента для снимка `30443` вернул те же пять ID и пути к существующим фотографиям.

На диске архив занимает около 2,9 ГиБ, распакованные фотографии — 3,2 ГиБ, клиентское окружение — 1,3 ГиБ, кэш модели — 85 МиБ, CSV полного каталога — 11 МиБ, индекс — 147,25 МиБ. Полный Docker-образ занимает около 11,9 ГиБ с учётом базовых слоёв. Чистый контейнер при проверке использовал около 185 МиБ памяти по `docker stats`.

## Данные для сдачи

Репозиторий на GitHub — `Ignitor21/mlops-course`, ветка — `project`. Для сдачи укажите адрес репозитория и полный хеш коммита, в котором сохранён этот отчёт. Хеш текущего коммита выводит `git rev-parse HEAD`.
