FROM nvcr.io/nvidia/tritonserver:25.08-py3

COPY triton_server/requirements.txt /tmp/search-requirements.txt
# Install our pinned runtime dependencies even if base-image metadata reports
# them as installed. The import check below verifies actual module availability.
RUN python3 -m pip install --no-cache-dir --ignore-installed -r /tmp/search-requirements.txt
RUN python3 -m pip check

COPY src/product_search /app/product_search
COPY model_repository /models
ENV PYTHONPATH=/app
ENV INDEX_DIR=/index
ENV PYTHONUNBUFFERED=1

RUN python3 -c "from product_search.serving import IndexService; print('Search service imports OK')"

CMD ["tritonserver", "--model-repository=/models", "--strict-model-config=true", "--allow-grpc=false", "--allow-metrics=false", "--exit-on-error=true"]
