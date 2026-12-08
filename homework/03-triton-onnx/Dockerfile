FROM nvcr.io/nvidia/tritonserver:25.02-py3@sha256:cac5c60eb969f6881e3d2c473e331a5232e1fd510d3fca56cc96e1835af5519d
RUN python3 -m pip install --no-cache-dir tokenizers==0.22.1
ENV TOKENIZERS_PARALLELISM=false
ENTRYPOINT ["tritonserver"]
CMD ["--model-repository=/models", "--disable-auto-complete-config", "--allow-gpu-metrics=false", "--pinned-memory-pool-byte-size=0"]
