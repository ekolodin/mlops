ARG TRITON_BASE=nvcr.io/nvidia/tritonserver:25.08-py3
FROM ${TRITON_BASE}

COPY requirements-search.txt /tmp/requirements-search.txt
RUN python3 -m pip install --no-cache-dir numpy==1.26.4 -r /tmp/requirements-search.txt

ENV OMP_NUM_THREADS=1
