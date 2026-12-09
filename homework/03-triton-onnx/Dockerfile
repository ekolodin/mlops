FROM nvcr.io/nvidia/tritonserver:25.08-py3

RUN python3 -m pip install --no-cache-dir --break-system-packages numpy==1.26.4 Pillow==11.3.0 perf-analyzer==2.60.0
COPY model_repository /models
