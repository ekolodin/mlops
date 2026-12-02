# NVIDIA Triton

Сегодня на занятии мы отправим изображение в Triton и получим эмбеддинг SigLIP 2 через ONNX Runtime. Затем подключим MLX через Python backend и повторим запрос. В конце сравним результаты и задержку обеих веток.

## Подготовка

Для полного примера нужны Mac с Apple Silicon, нативный Python 3.11–3.13 (`arm64`), Docker Desktop с Compose v2.30+ и `curl`. Команды выполняются из папки практики.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "tritonclient[http]==2.60.0" numpy==2.2.6 Pillow==11.3.0
python prepare.py
docker compose build
```

`prepare.py` скачивает готовый FP32-граф зрительного энкодера и внешние веса в `models/embedder-onnx/1/`. Вход — `pixel_values`, выход — `image_embeds`. Python-обработчик Triton преобразует JPEG в тензор `[1, 3, 256, 256]`. Энкодер возвращает 768 координат.

## 1. ONNX Runtime как бэкенд Triton

```bash
docker compose up -d --wait
python test.py onnx
```

Клиент [test.py](test.py) отправляет `img.jpeg` в ансамбль `ensemble-embedders` по HTTP на `localhost:8500`. Запрашиваем выход `EMBEDDING_ONNX`. Triton запускает предобработку, передаёт пиксели модели `embedder-onnx` и возвращает вектор. ONNX Runtime работает на CPU с двумя потоками.

Посмотрим `models/embedder-onnx/config.pbtxt` и `models/ensemble-embedders/config.pbtxt`. Первый файл описывает энкодер, второй связывает его с обработчиком изображения.

## 2. MLX через Python backend Triton

Для GPU Mac MLX запускается отдельным процессом в macOS. Модель `embedder-mlx` внутри Triton принимает тензор, передаёт его этому процессу и возвращает ответ в ансамбль. Клиент по-прежнему обращается к Triton.

```text
Клиент → Triton → image-processor → embedder-onnx → ONNX Runtime / CPU
                               └→ embedder-mlx  → MLX-процесс / Apple GPU
                                  Python backend   macOS, порт 8503
```

Установим MLX-Embeddings с закреплённой ревизией. В первом терминале запустим процесс MLX и дождёмся сообщения «MLX готов». При первом запуске скачивается около 1,5 ГБ весов SigLIP 2, включая текстовую часть модели.

```bash
python -m pip install "mlx-embeddings @ git+https://github.com/Blaizzy/mlx-embeddings.git@9b28270be81211f2b8daed0041aec65ea5dc4b28"
python mlx_server.py
```

Во втором терминале активируем то же окружение, подключим MLX-модель к Triton и отправим запрос.

```bash
source .venv/bin/activate
docker compose -f compose.yaml -f compose.mlx.yaml up -d --wait
python test.py mlx
```

Запрашиваем `EMBEDDING_MLX`. В [Python-бэкенде](mlx-models/embedder-mlx/1/model.py) метод `execute` отправляет пиксели по HTTP в формате NumPy `.npy`. Адрес `host.docker.internal` позволяет контейнеру обратиться к Mac. В [mlx_server.py](mlx_server.py) модель загружается один раз, а `mx.eval` дожидается результата GPU перед отправкой ответа. [Сеть Docker Desktop](https://docs.docker.com/desktop/features/networking/)

В `mlx-models/embedder-mlx/config.pbtxt` указан `KIND_CPU`, потому что экземпляр Python-бэкенда выполняет сетевой вызов на CPU. Сам SigLIP 2 исполняется на Apple GPU в процессе macOS. Конфигурация ансамбля с обеими ветками находится в `models/ensemble-embedders/configs/mlx.pbtxt`.

## 3. Сравнение и небольшое профилирование

```bash
python test.py both --profile
```

Скрипт последовательно запрашивает ONNX- и MLX-выходы, печатает максимальную разницу координат и косинус между эмбеддингами. Для каждого запроса выбирается один выход ансамбля, поэтому Triton исполняет нужную ветку.

Затем для каждой ветки выполняются три прогревочных и 20 измеряемых запросов. Итоговая таблица содержит медиану, p95 задержки и число запросов в секунду. Используем одного клиента, один JPEG и батч из одной картинки. p95 — время, в которое укладывается примерно 95% ответов в этой серии.

Измеряется полный путь от отправки JPEG до получения вектора. В него входят HTTP, предобработка и исполнение энкодера. У MLX дополнительно учитываются передача пикселей из контейнера на Mac и обратная передача эмбеддинга. По таблице сравниваем задержки этих двух сервисных путей. Для оценки времени самих вычислений понадобятся отдельные замеры внутри бэкендов. Короткую серию стоит повторить перед выводами о p95.

## Дополнительно. TensorRT на NVIDIA GPU

На Linux-машине с NVIDIA GPU и NVIDIA Container Toolkit можно запустить ансамбль ONNX + TensorRT. Сначала соберите движок на той GPU, где будет работать Triton.

```bash
mkdir -p gpu-models/embedder-trt/1
docker run --rm --gpus all \
  -v "$PWD/models/embedder-onnx/1:/encoder:ro" \
  -v "$PWD/gpu-models/embedder-trt/1:/engine" \
  nvcr.io/nvidia/tritonserver:25.08-py3 /usr/src/tensorrt/bin/trtexec \
  --onnx=/encoder/vision_model.onnx --saveEngine=/engine/model.plan \
  --minShapes=pixel_values:1x3x256x256 \
  --optShapes=pixel_values:4x3x256x256 \
  --maxShapes=pixel_values:4x3x256x256 --skipInference

docker compose -f compose.yaml -f compose.gpu.yaml up -d --wait
python test.py all --profile
```

Обе ветки этого варианта работают на NVIDIA GPU. Клиент получает `EMBEDDING_ONNX` и `EMBEDDING_TRT`.

## Завершение

```bash
docker compose logs --tail=100 triton
docker compose down
```

Процесс MLX в первом терминале остановите через `Ctrl+C`.
