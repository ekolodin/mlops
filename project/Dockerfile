FROM nvcr.io/nvidia/tritonserver:24.08-py3

COPY requirements-server.txt /tmp/requirements-server.txt
RUN python3 -m pip install --no-cache-dir -r /tmp/requirements-server.txt

CMD ["tritonserver", "--model-repository=/models"]
