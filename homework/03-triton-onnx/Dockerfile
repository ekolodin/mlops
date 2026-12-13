FROM nvcr.io/nvidia/tritonserver:25.08-py3
RUN pip install --no-cache-dir pillow==11.3.0
COPY preprocess.py /opt/hw03/preprocess.py
ENV PYTHONPATH=/opt/hw03
