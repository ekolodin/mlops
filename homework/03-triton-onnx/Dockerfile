# syntax=docker/dockerfile:1
FROM nvcr.io/nvidia/tritonserver:25.08-py3

RUN python3 -m pip install --no-cache-dir Pillow==13.0.0 numpy

COPY model_repository/ /models/
COPY model.onnx /models/encoder/1/model.onnx

CMD ["tritonserver", "--model-repository=/models"]
