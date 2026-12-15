# ДЗ 2

Сервис описывает фото по-английски. HTTP и gRPC запускаются из одного образа

## Что сделал
Описал сообщения gRPC, написал обработчики HTTP и gRPC, собрал образ. Ошибки входа в обоих протоколах идут через одну фунцию, HTTP отвечает 422, gRPC INVALID_ARGUMENT. Битый PNG и не ASCII символы в base64 тоже дают 422, а не 500

## Как запустить
Из папки starter
```
bash run_tools.sh python download_model.py
bash run_tools.sh python -m grpc_tools.protoc -Iproto --python_out=. --grpc_python_out=. proto/predict.proto
bash run_tools.sh pytest -q
docker build -t hw2:model .
docker volume create hw2-logs
bash ../verify_step3.sh
```
Последний скрипт поднимает оба контейнера и делает все проверки шага 3

## Проверка
pytest
```
33 passed, 1 warning in 9.54s
```
Клиент
```
OK: 4 captions × Python/HTTP/gRPC; 6 shared invalid inputs + invalid HTTP base64
```
Запись в папку с моделью
```
OSError: [Errno 30] Read-only file system: '/models/write-probe'
```
Запуск без весов
```
FileNotFoundError: Model files missing in /models
```
Журнал, запрос gRPC до замены контейнеров
```
{"time": 1797373458.15677, "protocol": "grpc", "max_new_tokens": 24, "caption": "In this image we can see two cats on the couch.", "model_version": "smolvlm-256m-7e3e67edbbed-caption-v1", "request_id": "84dce2b8185849bf8b423ae9115141f6", "image_sha256": "03e3947df1ec190bbcc1f3cf47e56a5b60f9415be1ba072d1837d49380538b5c"}
```
Он же после docker rm -f обоих контейнеров и нового запуска HTTP
```
{"time": 1797373458.15677, "protocol": "grpc", "max_new_tokens": 24, "caption": "In this image we can see two cats on the couch.", "model_version": "smolvlm-256m-7e3e67edbbed-caption-v1", "request_id": "84dce2b8185849bf8b423ae9115141f6", "image_sha256": "03e3947df1ec190bbcc1f3cf47e56a5b60f9415be1ba072d1837d49380538b5c"}
```

## Свои тесты
Первый берёт картинку ровно на лимите, 1024 на 1024 пикселя, и она должна пройти. Ловит ошибку когда в проверке стоит больше или равно вместо больше

Второй отправляет корректный GIF, его должны отклонить. Ловит случай когда проверяется только что файл читается как картинка

## ИИ
Использовал ИИ ассистента. Сам проверил, запустил тесты и клиент, поднял контейнеры, посмотрел обе ошибки и журнал до и после замены
