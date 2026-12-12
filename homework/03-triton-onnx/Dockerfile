FROM nvcr.io/nvidia/tritonserver:25.08-py3
COPY requirements-server.txt /tmp/requirements-server.txt
RUN python3 -m pip install --no-cache-dir -r /tmp/requirements-server.txt
COPY preprocessing.py /app/preprocessing.py
ENV PYTHONPATH=/app TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
CMD ["tritonserver", "--model-repository=/models", "--strict-model-config=true", "--exit-on-error=true"]
