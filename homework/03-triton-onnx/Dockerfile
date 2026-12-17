ARG TRITON_BASE=mlops-hw03-cpu:2.75.0
ARG TRITON_BUILD_BASE=mlops-hw03-buildbase:2.75.0

FROM ${TRITON_BUILD_BASE} AS onnxruntime
RUN mkdir -p /opt/ort \
    && curl -fsSL --retry 3 https://github.com/microsoft/onnxruntime/releases/download/v1.31.1/onnxruntime-linux-aarch64-1.31.1.tgz -o /tmp/ort.tgz \
    && echo '5317505e2da99be65f8e2775ba3c2afd6d2961fd78aba1bd8f56159f48820c78  /tmp/ort.tgz' | sha256sum -c - \
    && tar -xzf /tmp/ort.tgz -C /opt/ort --strip-components=1
RUN git clone --depth 1 --branch r26.11 https://github.com/triton-inference-server/onnxruntime_backend.git /tmp/backend \
    && cmake -S /tmp/backend -B /tmp/backend-build \
       -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/backend \
       -DTRITON_ENABLE_GPU=OFF -DTRITON_ENABLE_STATS=ON \
       -DTRITON_COMMON_REPO_TAG=r26.11 -DTRITON_CORE_REPO_TAG=r26.11 -DTRITON_BACKEND_REPO_TAG=r26.11 \
       -DTRITON_ONNXRUNTIME_INCLUDE_PATHS=/opt/ort/include -DTRITON_ONNXRUNTIME_LIB_PATHS=/opt/ort/lib \
    && cmake --build /tmp/backend-build --parallel 2 --target install \
    && cp -P /opt/ort/lib/libonnxruntime*.so* /opt/backend/backends/onnxruntime/

FROM ${TRITON_BASE}
COPY --from=onnxruntime /opt/backend/backends/onnxruntime/ /opt/tritonserver/backends/onnxruntime/
RUN python3 -m pip install --no-cache-dir --only-binary=:all: tokenizers==0.23.3
