import numpy as np
import onnxruntime as ort
import tritonclient.http as httpclient
from tokenizers import Tokenizer

ONNX_PATH = "model_repository/encoder_onnx/1/model.onnx"
TOK_PATH = "model_repository/preprocess/1/tokenizer.json"
URL = "localhost:8000"
MODEL = "ensemble"

TEXT = "This is a sanity check sentence for the ensemble."


def local_embedding(text):
    tok = Tokenizer.from_file(TOK_PATH)
    tok.enable_padding(pad_id=0, pad_token="[PAM]")
    tok.enable_truncation(max_length=64)
    enc = tok.encode_batch([text])[0]
    ids = np.array([enc.ids], dtype=np.int64)
    mask = np.array([enc.attention_mask], dtype=np.int64)
    sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    out = sess.run(["EMBEDDING"], {"INPUT_IDS": ids, "ATTENTION_MASK": mask})[0]
    return out


def triton_embedding(text):
    client = httpclient.InferenceServerClient(url=URL)
    inp = httpclient.InferInput("TEXT", [1, 1], "BYTES")
    inp.set_data_from_numpy(np.array([[text]], dtype=object))
    out = client.infer(
        MODEL,
        inputs=[inp],
        outputs=[httpclient.InferRequestedOutput("EMBEDDING")],
    )
    return out.as_numpy("EMBEDDING")


def main():
    local = local_embedding(TEXT)
    remote = triton_embedding(TEXT)
    print("local shape:", local.shape, "remote shape:", remote.shape)
    assert local.shape == remote.shape, f"shape mismatch {local.shape} vs {remote.shape}"
    err = float(np.max(np.abs(local - remote)))
    print(f"max abs error: {err:.2e}")
    if err > 1e-4:
        raise SystemExit(f"sanity check FAILED: error {err:.2e} > 1e-4")
    print("sanity check OK")


if __name__ == "__main__":
    main()
