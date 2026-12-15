import numpy as np
import onnxruntime as ort
import tritonclient.http as httpclient

from transformers import AutoTokenizer

from export import MODEL_NAME, REVISION, ONNX_PATH, tokenize


TRITON_URL = "localhost:8000"
ENSEMBLE_NAME = "ensemble"
TEST_TEXT = "I love cats"


def local_inference(text):
    """Получение эмбеддинга локально через ONNX Runtime."""

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        revision=REVISION
    )

    input_ids, attention_mask = tokenize(
        tokenizer,
        [text]
    )

    session = ort.InferenceSession(
        ONNX_PATH,
        providers=["CPUExecutionProvider"]
    )

    inputs = {
        "TOKEN_IDS": input_ids.numpy(),
        "ATTENTION_MASK": attention_mask.numpy()
    }

    embedding = session.run(
        ["EMBEDDING"],
        inputs
    )[0]

    return embedding


def triton_inference(text):
    """Получение эмбеддинга через Triton Ensemble."""

    client = httpclient.InferenceServerClient(
        url=TRITON_URL
    )

    # Проверка готовности ансамбля
    if not client.is_model_ready(ENSEMBLE_NAME):
        raise RuntimeError("Ансамбль Triton не готов")

    input_data = np.array(
        [[text.encode("utf-8")]],
        dtype=object
    )

    triton_input = httpclient.InferInput(
        "TEXT",
        input_data.shape,
        "BYTES"
    )

    triton_input.set_data_from_numpy(input_data)
    triton_output = httpclient.InferRequestedOutput(
        "EMBEDDING"
    )

    # Отправка запроса
    result = client.infer(
        model_name=ENSEMBLE_NAME,
        inputs=[triton_input],
        outputs=[triton_output]
    )

    embedding = result.as_numpy("EMBEDDING")

    return embedding


def compare_embeddings(local_result, triton_result):
    """Проверка формы и численной близости эмбеддингов."""

    expected_shape = (1, 384)

    for name, result in [
        ("Local", local_result),
        ("Triton", triton_result)
    ]:
        if result.shape != expected_shape:
            raise ValueError(
                f"{name}: неверная форма {result.shape}"
            )

        if not np.isfinite(result).all():
            raise ValueError(
                f"{name}: обнаружены NaN или Inf"
            )

    np.testing.assert_allclose(
        local_result,
        triton_result,
        rtol=1e-3,
        atol=1e-4
    )

    max_error = np.max(
        np.abs(local_result - triton_result)
    )

    return max_error


def main():
    print("Контрольный текст:", TEST_TEXT)

    local_result = local_inference(TEST_TEXT)
    triton_result = triton_inference(TEST_TEXT)

    print("Local shape:", local_result.shape)
    print("Triton shape:", triton_result.shape)

    max_error = compare_embeddings(
        local_result,
        triton_result
    )

    print(f"Max absolute error: {max_error:.2e}")
    print("Sanity check passed!")


if __name__ == "__main__":
    main()