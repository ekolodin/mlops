FROM python:3.13.12-slim
WORKDIR /app

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt

COPY proto/ ./proto/
RUN python -m grpc_tools.protoc -Iproto \
    --python_out=. --grpc_python_out=. proto/predict.proto

COPY model.py service.py ./
ENV MODEL_DIR=/models \
    LOG_PATH=/logs/requests.jsonl \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

EXPOSE 8000 50051
ENTRYPOINT ["python", "service.py"]
