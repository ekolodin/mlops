FROM python:3.13.12-slim
WORKDIR /app

# Установите зависимости для CPU. Скопируйте model.py, service.py и proto/.
COPY requirements.txt .
RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt

COPY model.py service.py ./
COPY proto/ ./proto/
# Сгенерируйте классы Protobuf при сборке: в чистом клоне этих файлов нет.
RUN python -m grpc_tools.protoc -Iproto \
    --python_out=. --grpc_python_out=. proto/predict.proto
# Настройте запуск python service.py в режиме http или grpc.
# Веса будут подключены в /models, а общий журнал — в /logs/requests.jsonl.
# Настройки для работы без сети приведены в шаге 2 задания.
ENV MODEL_DIR=/models \
    LOG_PATH=/logs/requests.jsonl \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PYTHONUNBUFFERED=1

ENTRYPOINT ["python", "service.py"]