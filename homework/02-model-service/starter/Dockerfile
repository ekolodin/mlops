FROM python:3.13.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/models \
    LOG_PATH=/logs/requests.jsonl \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HOME=/tmp/hf

WORKDIR /app

COPY requirements.txt .
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY model.py service.py ./
COPY proto/ proto/
RUN python -m grpc_tools.protoc -Iproto --python_out=. --grpc_python_out=. proto/predict.proto

# Новый том hw2-logs при первом подключении получит владельца app от этой папки
RUN useradd --system --uid 10001 app && mkdir /logs && chown app /logs
USER app

EXPOSE 8000 50051
ENTRYPOINT ["python", "service.py"]
