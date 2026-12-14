FROM nvcr.io/nvidia/tritonserver:25.08-py3
# Зависимости Python-бэкенда faiss_search. Эмбеддинги в контейнере не считаются.
RUN python3 -m pip install --no-cache-dir faiss-cpu==1.12.0 numpy==2.2.6
