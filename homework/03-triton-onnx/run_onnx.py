import numpy as np
import onnxruntime as ort

session = ort.InferenceSession(
    "model.onnx",
    providers=["CPUExecutionProvider"]
)

image = np.random.rand(1, 3, 224, 224).astype(np.float32)

result = session.run(
    ["EMBEDDING"],
    {"PIXELS": image}
)[0]

print("Input:", image.shape)
print("Output:", result.shape)
print(result[0, :10])