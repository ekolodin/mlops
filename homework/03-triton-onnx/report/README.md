# ДЗ-3. MobileNetV3 в ONNX и NVIDIA Triton

## 1. Модель и окружение

Модель: `timm/mobilenetv3_small_100.lamb_in1k`, ревизия Hugging Face `76b303ec28c466e9df37f4745dfb7aef20ab87ae`. Классификатор отключён (`num_classes=0`), модель переведена в `eval()`. На вход подаётся FP32-тензор `[B, 3, 224, 224]`, на выходе — вектор признаков `[B, 1024]`.

Эксперименты проведены на Windows, Docker Desktop, CPU Intel Core 5 220H (12 ядер, 16 логических процессоров). GPU для инференса не использовался. Triton 2.60.0, образ `nvcr.io/nvidia/tritonserver:25.08-py3`; SDK — `25.08-py3-sdk`.

Основные версии локальных библиотек:

| Библиотека | Версия |
|---|---|
| torch | 2.15.0+cpu |
| torchvision | 0.29.2+cpu |
| timm | 1.0.32 |
| huggingface_hub | 2.7.0 |
| onnx | 1.23.2 |
| onnxruntime | 1.32.0 |
| onnxscript | 0.7.2 |
| onnx-ir | 1.2.0 |
| numpy | 2.5.4 |
| pillow | 13.0.0 |
| protobuf | 7.37.0 |
| ultralytics-thop | 2.2.5 |

В контейнере используются отдельно закреплённые версии: torch 2.8.0, torchvision 0.23.0 (CPU), timm 1.0.32, Pillow 13.0.0, NumPy 1.26.4 (см. Dockerfile). Версия ONNX Runtime внутри Triton определяется базовым образом. Совместимость с локальной предобработкой проверена на контрольном изображении.

Команды ниже рассчитаны на PowerShell из каталога `homework/03-triton-onnx`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.15.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install timm==1.0.32 huggingface_hub==2.7.0 onnx==1.23.2 onnxruntime==1.32.0 onnxscript==0.7.2 onnx-ir==1.2.0 numpy==2.5.4 pillow==13.0.0 protobuf==7.37.0 ultralytics-thop==2.2.5
```

## 2. Экспорт и проверка чисел

```powershell
.\.venv\Scripts\python.exe export.py
Copy-Item model.onnx model_repository/encoder/1/model.onnx -Force
```

`export.py` загружает веса указанной ревизии через Hugging Face и экспортирует модель в один файл `model.onnx` (`dynamo=True`, `dynamic_shapes`, синтетический батч из двух объектов, opset 18, `external_data=False`). Имена тензоров: `PIXELS` и `EMBEDDING`. Веса и ONNX-файлы не включаются в Git.

Один экспортированный файл проверен функцией `check_export` на одинаковых входах PyTorch и ONNX Runtime:

| B | Форма выхода | Максимальная абсолютная ошибка |
|---:|---|---:|
| 1 | [1, 1024] | 6.68e-6 |
| 4 | [4, 1024] | 2.15e-5 |

Обе проверки прошли. Дополнительно ONNX Runtime запускался отдельно (`run_onnx.py`), без импорта PyTorch. Значения ошибок могут немного отличаться при повторном запуске из-за случайных тестовых входов.

## 3. Оценка вычислений и Roofline

```powershell
.\.venv\Scripts\python.exe complexity.py
```

При входе `[1, 3, 224, 224]` THOP вернул 61 166 272 условных операций и 1 517 856 параметров. Прямой подсчёт параметров PyTorch дал то же число: 1 517 856.

THOP учитывает свёртки, нормализацию и adaptive average pooling по собственным правилам. Identity, ReLU, Sequential и Flatten не добавляют операций в этом подсчёте. Не все операции модели и активации покрываются счётчиком. Для свёрток один MAC считаем за два FLOP; остальные учитываем по правилам THOP. Сумма MAC свёрток по формам выходов составляет 55 486 400. Поэтому оценка FLOP равна 61 166 272 + 55 486 400 = **116 652 672 FLOP** на изображение. Это оценка, а не аппаратный замер.

Для Conv2d без учёта дополнительных операций:

- FLOP = 2 × B × Hout × Wout × Cout × (Cin / groups) × Kh × Kw.
- Трафик = 4 × (B × Cin × Hin × Win + P + B × Cout × Hout × Wout), где P — число параметров слоя (включая bias, если есть).
- AI = FLOP / трафик.

Каждый вход, веса и выход учитываются по одному разу, FP32 — 4 байта на элемент. Кэш, промежуточные буферы и особенности реализации не учитываются.

Выбранные слои (формы без оси батча):

| Слой | Вход | Выход | Ядро | Groups | P |
|---|---|---|---|---:|---:|
| Standard | [3,224,224] | [16,112,112] | 3×3 | 1 | 432 |
| Depthwise | [16,112,112] | [16,56,56] | 3×3 | 16 | 144 |
| Pointwise | [576,1,1] | [1024,1,1] | 1×1 | 1 | 590848 |

По [спецификации NVIDIA A10](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a10/pdf/datasheet-new/nvidia-a10-datasheet.pdf): FP32 31,2 TFLOP/s, пропускная способность памяти 600 GB/s. Порог Roofline = 31,2·10^12 / (600·10^9) = 52 FLOP/байт. A10 используется только как теоретический ориентир, реальные тесты выполнены на CPU.

| Слой | B | FLOP | Трафик, байт | FLOP/байт | Ограничение на A10 |
|---|---:|---:|---:|---:|---|
| Standard | 4 | 43352064 | 5621440 | 7.71 | memory |
| Standard | 32 | 346816512 | 44959424 | 7.71 | memory |
| Standard | 128 | 1387266048 | 179832512 | 7.71 | memory |
| Standard | 512 | 5549064192 | 719324864 | 7.71 | memory |
| Depthwise | 4 | 3612672 | 4014656 | 0.90 | memory |
| Depthwise | 32 | 28901376 | 32113216 | 0.90 | memory |
| Depthwise | 128 | 115605504 | 128451136 | 0.90 | memory |
| Depthwise | 512 | 462422016 | 513802816 | 0.90 | memory |
| Pointwise | 4 | 4718592 | 2388992 | 1.98 | memory |
| Pointwise | 32 | 37748736 | 2568192 | 14.70 | memory |
| Pointwise | 128 | 150994944 | 3182592 | 47.44 | memory |
| Pointwise | 512 | 603979776 | 5640192 | 107.08 | compute |

Для Pointwise при росте батча одни и те же веса используются для большего числа изображений, поэтому их доля в трафике на изображение уменьшается. AI увеличивается с 1,98 до 107,08 FLOP/байт. При B=512 теоретический предел меняется с memory-bound на compute-bound. Для двух других выбранных слоёв в этой оценке преобладает трафик активаций. Большие батчи не запускались: это расчёт по формулам.

## 4. Сервис в Triton

Ансамбль принимает `IMAGE_BASE64` (BYTES, форма `[B,1]`). Python-бэкенд декодирует Base64, открывает изображение через Pillow, переводит в RGB и применяет преобразования `timm` по конфигурации модели. Тензор `PIXELS` передаётся энкодеру ONNX Runtime, который возвращает `EMBEDDING`. Все вычислительные экземпляры работают на CPU. Максимальный батч — 16, по одному экземпляру предобработки и энкодера; dynamic batching в конфигурациях не включён.

Структура `model_repository/`:

```text
model_repository/
  preprocess/config.pbtxt
  preprocess/1/model.py
  encoder/config.pbtxt
  encoder/1/model.onnx  # генерируется локально
  ensemble/config.pbtxt
  ensemble/1/.gitkeep
```

Команды запуска (создание сети требуется при первом запуске):

```powershell
docker build -t hw3:triton .
docker network create hw3-network
docker run -d --name triton --network hw3-network --shm-size=1g -p 127.0.0.1:8000:8000 -p 127.0.0.1:8001:8001 -p 127.0.0.1:8002:8002 --mount "type=bind,source=$PWD/model_repository,target=/models,readonly" hw3:triton tritonserver --model-repository=/models
docker logs --tail 60 triton
curl.exe -i http://localhost:8000/v2/models/ensemble/ready
```

В логах все три модели (`encoder`, `preprocess`, `ensemble`) получили статус READY. Проверка готовности вернула HTTP 200. При старте зафиксировано сообщение об ошибке создания CUDA-потока ансамбля из-за версии драйвера; оно не помешало работе CPU-сервиса.

Контрольный вход — `photo.jpg`. Изображение вручную отправлено через HTTP в ансамбль; получен вектор из 1024 координат. Сравнение с локальным ONNX Runtime:

```powershell
.\.venv\Scripts\python.exe sanity_check.py
```

```text
Max error: 0.0
Sanity check passed
```

Проверка формы и `np.testing.assert_allclose` (rtol=atol=1e-4) прошла. Некорректный Base64 `%%%` отклонён с сообщением `in ensemble 'ensemble', Only base64 data is allowed`.

Команды ручного запроса и проверки некорректного ввода:

```powershell
$base64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes("$PWD\photo.jpg"))
$body = @{inputs = @(@{name = 'IMAGE_BASE64'; shape = @(1,1); datatype = 'BYTES'; data = @($base64)})} | ConvertTo-Json -Depth 10
$result = Invoke-RestMethod -Uri 'http://localhost:8000/v2/models/ensemble/infer' -Method Post -ContentType 'application/json' -Body $body
$result.outputs[0].shape
$result.outputs[0].data[0..9]
$bad = $body | ConvertFrom-Json
$bad.inputs[0].data = @('%%%')
try {
    Invoke-RestMethod -Uri 'http://localhost:8000/v2/models/ensemble/infer' -Method Post -ContentType 'application/json' -Body ($bad | ConvertTo-Json -Depth 10)
} catch {
    $_.Exception.Response.StatusCode.value__
    $_.ErrorDetails.Message
}
.\.venv\Scripts\python.exe sanity_check.py
```

## 5. Нагрузочное тестирование

В каждом запросе одно изображение (B=1). Используются одинаковый контрольный вход, HTTP, один экземпляр каждого компонента и неизменная конфигурация сервера. Прогрев — 10 запросов перед каждым измерением.

```powershell
.\.venv\Scripts\python.exe -c "import json, base64; s=base64.b64encode(open('photo.jpg','rb').read()).decode(); json.dump({'data':[{'IMAGE_BASE64':[s]}]},open('inputs.json','w'))"

docker run --rm --network hw3-network --mount "type=bind,source=$PWD,target=/work" -w /work nvcr.io/nvidia/tritonserver:25.08-py3-sdk perf_analyzer -m ensemble -i http -u triton:8000 -b 1 --input-data inputs.json --warmup-request-count=10 --concurrency-range 1 --percentile=95 -f results_c1.csv

docker run --rm --network hw3-network --mount "type=bind,source=$PWD,target=/work" -w /work nvcr.io/nvidia/tritonserver:25.08-py3-sdk perf_analyzer -m ensemble -i http -u triton:8000 -b 1 --input-data inputs.json --warmup-request-count=10 --concurrency-range 4 --percentile=95 --measurement-interval 15000 --max-trials 15 -f results_c4.csv
```

Запуски проведены отдельно: SDK не поддерживает `--warmup-request-count` совместно с несколькими значениями concurrency за один запуск. Для C=4 первоначальный тест не стабилизировался на окнах по 5 секунд, поэтому окно увеличено до 15 секунд и число попыток — до 15. Для C=1 использовано стандартное окно 5 секунд. Это различие в методике замеров следует учитывать при сравнении.

Результаты: `results_c1.csv`, `results_c4.csv`; дополнительные CSV для компонентов `encoder` и `preprocess` созданы самой утилитой.

| Concurrency | Throughput, изображений/с | p50, мс | p95, мс | p99, мс |
|---:|---:|---:|---:|---:|
| 1 | 64.7404 | 14.838 | 20.889 | 25.363 |
| 4 | 90.8507 | 41.364 | 59.395 | 69.928 |

При переходе к четырём одновременным запросам throughput вырос примерно на 40,3%, а p95 — в 2,84 раза. Сервер в целом обрабатывает больше изображений за секунду, но отдельный клиент ждёт дольше. p95 — задержка, в которую укладывается примерно 95% ответов.

При C=4 средняя серверная задержка составила 43,202 мс, из них очередь предобработки — 29,856 мс (около 69%), вычисления предобработки — 10,387 мс, непосредственно ONNX-инференс — 2,282 мс. По этим измерениям основное узкое место — предобработка и ожидание её единственного экземпляра. В общем CSV ансамбля часть внутренних очередей отражается в `Network+Server Send/Recv`; детализация компонентов в выводе perf_analyzer позволяет отделить эту задержку от сетевой. Увеличение числа экземпляров предобработки можно исследовать отдельно, но в этом эксперименте конфигурация не менялась.

## 6. Использование ИИ

ChatGPT помогал с объяснением технологий, написанием скриптов и конфигураций, подбором команд, анализом измерений и оформлением отчёта. Самостоятельно запускал скрипты, проверял совпадение PyTorch/ONNX, собирал Docker-образ, запускал Triton, отправлял свою фотографию и некорректный Base64, проверял результат sanity check и проводил нагрузочные тесты. Числа в отчёте получены из локальных запусков и CSV, а не сгенерированы ИИ.
