import torch
import timm
from time import perf_counter
from PIL import Image
from timm.data import resolve_model_data_config, create_transform

model = timm.create_model(
    "mobilenetv3_small_100.lamb_in1k",
    pretrained=True,
    num_classes=0
)

model.eval()

photo = Image.open("photo.jpg").convert("RGB")

config = resolve_model_data_config(model)
transform = create_transform(**config, is_training=False)

image = transform(photo).unsqueeze(0)
image = image.repeat(4, 1, 1, 1)

with torch.inference_mode():
    embedding = model(image)

print("Input:", image.shape)
print("Output:", embedding.shape)
print(embedding[0, :10])

for i in range(4):
    print(embedding[i, :5])

print(torch.allclose(embedding[0], embedding[3]))

with torch.inference_mode():
    for batch_size in [16, 8, 4, 2, 1]:
        batch = image[:1].repeat(batch_size, 1, 1, 1)

        for _ in range(5):
            model(batch)

        start = perf_counter()

        for _ in range(20):
            model(batch)

        elapsed = (perf_counter() - start) / 20

        print(
            f"Batch: {batch_size:2} | "
            f"Latency: {elapsed * 1000:.2f} ms | "
            f"Throughput: {batch_size / elapsed:.2f} img/s"
        )