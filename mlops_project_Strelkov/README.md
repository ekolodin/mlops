# Поиск новостей по заголовку

Помню заголовок на английском и ищу статью в архиве AG News. Клиент показывает пять ближайших описаний из 100 000. Всё считается на CPU

## Запуск
Нужны Python 3.12, uv, зависимости из requirements.txt (версии там зафиксированы), nvidia-pytriton 0.7.0 (внутри Triton 2.51.0) и библиотека libpython3.12 (в Ubuntu пакет libpython3.12t64). Команды из корня проекта

В первом терминале
```bash
uv venv --python /usr/bin/python3.12
uv pip install -r requirements.txt
uv pip install --no-deps nvidia-pytriton==0.7.0
.venv/bin/python build_index.py
./run_triton.sh
```
Сборка сама скачивает данные, токенизатор и веса в папку data. Повторно скачивать не надо. PyTriton ставлю без зависимостей, из него нужен только готовый сервер и Python backend

Когда в логе появится search | 1 | READY, во втором терминале
```bash
.venv/bin/python client.py "Wrigley to buy Life Savers, Altoids from Kraft"
.venv/bin/python -m pytest -q -s
```
Если сервер на другом адресе, он в переменной TRITON_URL, по умолчанию http://127.0.0.1:8000. Остановка по Ctrl+C. Сообщения про CUDA без видеокарты не мешают

Для прототипа можно собрать индекс на 1000 статей
```bash
.venv/bin/python build_index.py --limit 1000
```
Сборки пишут в одни файлы. Перед сменой остановите сервер, пересоберите индекс и запустите снова. Тесты рассчитаны на полный каталог

### Docker
После сборки индекса сервер можно запустить из образа nvcr.io/nvidia/tritonserver:25.02-py3. Локальный сервер надо остановить, он занимает порт 8000
```bash
docker compose --progress=plain up -d --build --wait
.venv/bin/python -m pytest -q -s
docker compose down
```
Если у контейнера нет доступа к PyPI, заранее скачайте пакеты в папку wheels, сборка возьмёт их оттуда
```bash
python3.12 -m pip download --only-binary=:all: -d wheels numpy==1.26.4 faiss-cpu==1.10.0
```

## Данные и поиск
- Данные AG News, файл train.csv по зафиксированному коммиту, 120 000 строк. Сборка проверяет SHA-256, меняет обратные слеши на пробелы и убирает лишние пробелы. Остаётся 118 624 разных непустых описания. Беру первые 100 000 в исходном порядке, из повторов первую статью
- ID это номер строки в таблице news.csv с нуля. В таблице заголовок и описание, в индексе только описание. Статью по ID открывает фунция load_news из common.py, например load_news()[90000]
- Модель minishlab/potion-base-8M, ревизия bf8b056651a2c21b8d2565580b8569da283cab23. Даёт готовые векторы токенов. Токенизатор приводит текст к нижнему регистру. И описание и запрос кодирую одинаково, беру токены без служебных, усредняю векторы и делю на L2 норму. Получается 256 чисел FP32
- Индекс FAISS IndexFlatIP, векторы добавляются по 1000. Скалярное произведение единичных векторов это косинустная близость. Сравнивается направление, длина заголовка и описания не мешает
- В Triton одна модель search. При старте читает индекс в память. Клиент шлёт только вектор EMBEDDING FP32[256] по HTTP и получает NEIGHBOR_IDS INT64[5], первым ближайший

Сборка печатает число векторов, размерность и число ID. Повторная сборка даёт те же файлы
```
Векторов: 100000, размерность: 256, уникальных ID: 100000
news.csv   a4796faf52e96b4889d3d41cb28a6ac7e5dca0376c88f4b300698e5e81aef94e
news.faiss c62ab2e1204efe39060fea973582eb538e4a4e68a0a3cbda70f11f21f0e87e8b
```

## Результаты
На полном каталоге pytest прошёл все 12 тестов

| Проверка | Результат |
| --- | --- |
| Заново закодировать 10 описаний, первый ID и все пять ID в каталоге | 10 из 10 первые |
| Отправить 255 чисел, затем правильный вектор статьи 0 | HTTP 400, потом первым вернулся 0 |
| Найти статью по заголовку | Hit@5 = 3/10 = 30% |

Описания, которые отличаются только регистром, дают одинаковые векторы, таких 18. Для проверки взял ID без двойников, тест это проверяет

Для заголовков заранее взял статьи с ID 0, 10 000 и дальше до 90 000. Ожидаемый ID это описание из той же строки AG News. Тест проверяет, что заголовки не совпадают с описаниями из индекса. Нашлись 40 000, 50 000 и 70 000. Запросов всего десять, так что 30% говорят только про них

### Пример ответа
Запрос Wrigley to buy Life Savers, Altoids from Kraft. Сервер вернул [90232, 90115, 90492, 90541, 90817]. Клиент открыл описания

| ID | Описание из каталога |
| ---: | --- |
| 90232 | Chicago-based Wm. Wrigley Jr. Co., maker of Juicy Fruit and Wrigley Spearmint gum, is spending $1.48 billion to buy Life Savers and Altoids mints from Kraft. |
| 90115 | Wm. Wrigley Jr. Co., the world #39;s largest gum maker, agreed to buy brands including Altoids mints and Life Savers for $1.48 billion from Kraft Foods Inc. |
| 90492 | Looking to extend more of its marketing might from gum to candy, Wm. Wrigley Jr. announced Monday it has agreed to buy Life Savers and Altoids from Kraft Foods in a $1. |
| 90541 | Candy and gum maker Wm. Wrigley Jr. Co. announced Monday it has agreed to buy a number of candy brands, including Life Savers and Altoids, from Kraft Foods for $1. |
| 90817 | CHICAGO - Candy and gum maker Wm. Wrigley Jr. Co. said Monday that it agreed to buy a number of candy brands, including Life Savers and Altoids, from Kraft Foods for $1. |

Ожидался 90000, так что это промах. Все пять заметок про одну сделку, Wrigley покупает Life Savers и Altoids у Kraft. В исходной статье первая фраза говорит those brands, а сумма написана словами. В первой найденной оба бренда и продавец в одном предложении. Нужное событие нашлось, но для Hit@5 считается только конкретная статья

## Затраты
Замеры в новом окружении, файлы уже скачаны. Время внутри скрипта сборки, память через time

| Статей | Время | Индекс | Пик RAM при сборке |
| ---: | ---: | ---: | ---: |
| 1 000 | 0,45 с | 0,98 МиБ | 130 МиБ |
| 100 000 | 7,72 с | 97,66 МиБ | 299 МиБ |

После запросов Triton вместе с Python backend занимает около 179 МиБ памяти. Папка data на диске 179 МиБ, окружение .venv 379 МиБ
