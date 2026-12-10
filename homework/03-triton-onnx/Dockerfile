FROM nvcr.io/nvidia/tritonserver:25.08-py3

RUN python3 -m pip install --no-cache-dir \
    torch==2.8.0 torchvision==0.23.0 \
    --index-url https://download.pytorch.org/whl/cpu

RUN python3 -m pip install --no-cache-dir \
    timm==1.0.32 pillow==13.0.0 numpy==1.26.4