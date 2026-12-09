FROM nvcr.io/nvidia/tritonserver:25.08-py3

# Зависимость Python-бэкенда preprocess: токенизатор Hugging Face (без torch).
RUN pip install --no-cache-dir transformers==5.27.0

# Токенизатор берётся из model_repository/preprocess/1/tokenizer, в сеть не ходим.
ENV HF_HUB_OFFLINE=1
