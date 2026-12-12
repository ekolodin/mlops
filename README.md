# Промышленная разработка ML

Курс для студентов старших курсов о том, как превратить ML-эксперимент в
проверяемую, воспроизводимую и работающую систему. Учимся организовывать код
и зависимости, управлять данными и экспериментами, тестировать модели,
автоматизировать процессы и передавать результат в эксплуатацию.

Программа также охватывает мониторинг, масштабирование, оптимизацию на NVIDIA GPU,
ONNX, TensorRT, Triton Inference Server и интеграцию ML с приложениями.
Теория закрепляется практикой на коде и данных. Предполагается знакомство с
Python, Git и основами машинного обучения.

## Темы


| №   | Тема                                                                             | Материалы                                                                                                                          |
| --- | -------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| 01  | [Основы MLOps и инструментарий](01-mlops-fundamentals/README.md)                 | [Слайды](01-mlops-fundamentals/slides/slides.pdf) · [Практика](01-mlops-fundamentals/practice/README.md)                           |
| 02  | [Стандартизация кода и документация](02-code-and-data/README.md)                 | [Слайды](02-code-and-data/slides/slides.pdf) · [Практика: качество кода и документация](02-code-and-data/practice/README.md)       |
| 03  | [Хранение и версионирование данных](03-data-storage/README.md)                   | [Слайды](03-data-storage/slides/slides.pdf) · [Практика: версии данных и DVC](03-data-storage/practice/README.md)                  |
| 04  | [Трекинг экспериментов и мониторинг ML-систем](04-experiment-tracking/README.md) | [Слайды](04-experiment-tracking/slides/slides.pdf) · [Практика: эксперименты и метрики](04-experiment-tracking/practice/README.md) |
| 05  | [Автоматизация и масштабирование ML-процессов](05-automation-scaling/README.md)  | [Слайды](05-automation-scaling/slides/slides.pdf) · [Практика: Docker и Airflow](05-automation-scaling/practice/README.md)                                                                                  |
| 06  | NVIDIA GPU и CUDA | [Слайды](06-nvidia-cuda/slides/slides.pdf) |
| 07  | Интеграция и оптимизация с ONNX и TensorRT | [Слайды](07-onnx-tensorrt/slides/slides.pdf) |
| 08 | NVIDIA Triton Inference Server | [Слайды](08-triton-inference-server/slides/slides.pdf) · [Практика](08-triton-inference-server/practice/README.md) |
| 09 | Приближённый поиск соседей | [Слайды](09-ann/slides/slides.pdf) · [Практика](09-ann/practice/README.md) |


Дальнейшие темы будут добавляться постепенно.

## Домашние задания


| №   | Задание                                                         | Что закрепляем                                        |
| --- | --------------------------------------------------------------- | ----------------------------------------------------- |
| 01  | [Python-пакет с C++-биндингами](homework/01-bindings/README.md) | pybind11, CMake, wheel, чистый env и тесты; 13 баллов |
| 02 | [Модель как сервис: Docker и gRPC](homework/02-model-service/README.md) | Docker, bind mount, volume, gRPC/Protobuf; сдал / не сдал |
| 03 | [Модель в ONNX и NVIDIA Triton](homework/03-triton-onnx/README.md) | Экспорт, арифметическая интенсивность, ансамбль и нагрузочный тест. Сдал / не сдал |


ДЗ-1 — отдельная работа после первой темы; для него нужны основы C++и компилятор C++17.

## Оценивание

Итоговая оценка складывается из трёх домашних заданий и проекта.
Максимум за курс — 10 баллов.


| Работа    | Максимум в итоговой оценке |
| --------- | -------------------------- |
| [ДЗ-1](homework/01-bindings/README.md) | 2                          |
| ДЗ-2      | 2                          |
| [ДЗ-3](homework/03-triton-onnx/README.md) | 2                          |
| [Проект: сервис поиска похожих объектов](project/README.md) | 4                          |
| **Всего** | **10**                     |
