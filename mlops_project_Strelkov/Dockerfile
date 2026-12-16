FROM nvcr.io/nvidia/tritonserver:25.02-py3

RUN --mount=type=bind,target=/build \
    if [ -d /build/wheels ]; then \
        export PIP_NO_INDEX=1 PIP_FIND_LINKS=/build/wheels; \
    fi && \
    timeout -k 10s 180s python3 -m pip install --no-cache-dir --disable-pip-version-check \
        --only-binary=:all: --timeout 15 --retries 2 numpy==1.26.4 faiss-cpu==1.10.0

WORKDIR /
CMD ["tritonserver", "--model-repository=/models"]
