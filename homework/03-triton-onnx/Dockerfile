FROM nvcr.io/nvidia/tritonserver:25.08-py3
RUN python3 -m pip install --no-cache-dir Pillow==11.3.0
CMD ["tritonserver", "--model-repository=/models", "--model-control-mode=explicit", "--load-model=ensemble"]
