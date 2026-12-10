import base64
from io import BytesIO

import numpy as np
from PIL import Image
import timm
from timm.data import resolve_model_data_config, create_transform
import triton_python_backend_utils as pb_utils


class TritonPythonModel:

    def initialize(self, args):
        model = timm.create_model(
            "mobilenetv3_small_100.lamb_in1k",
            pretrained=False,
            num_classes=0
        )
        config = resolve_model_data_config(model)
        self.transform = create_transform(
            **config, is_training=False
        )

    def execute(self, requests):
        responses = []

        for request in requests:
            try:
                images = pb_utils.get_input_tensor_by_name(
                    request, "IMAGE_BASE64"
                ).as_numpy()

                pixels = []

                for encoded in images.flatten():
                    raw = base64.b64decode(encoded, validate=True)

                    with Image.open(BytesIO(raw)) as photo:
                        tensor = self.transform(photo.convert("RGB"))

                    pixels.append(tensor.numpy())

                output = pb_utils.Tensor(
                    "PIXELS", np.stack(pixels)
                )

                response = pb_utils.InferenceResponse(
                    output_tensors=[output]
                )

            except (ValueError, OSError, SyntaxError,
                    Image.DecompressionBombError) as error:
                response = pb_utils.InferenceResponse(
                    error=pb_utils.TritonError(
                        str(error), pb_utils.TritonError.INVALID_ARG
                    )
                )

            responses.append(response)

        return responses