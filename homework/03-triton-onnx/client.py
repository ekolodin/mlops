"""HTTP client: only raw text crosses the public ensemble boundary."""

import argparse

import numpy as np
import tritonclient.http as httpclient

from settings import EMBED_DIM, ENSEMBLE, MAX_BATCH


def infer(client, texts):
    if not 1 <= len(texts) <= MAX_BATCH:
        raise ValueError(f"Expected 1..{MAX_BATCH} texts")
    raw = np.asarray([[text.encode("utf-8")] for text in texts], dtype=object)
    inp = httpclient.InferInput("TEXT", raw.shape, "BYTES")
    inp.set_data_from_numpy(raw)
    result = client.infer(
        ENSEMBLE, [inp], outputs=[httpclient.InferRequestedOutput("EMBEDDING")]
    ).as_numpy("EMBEDDING")
    if result is None or result.shape != (len(texts), EMBED_DIM):
        raise AssertionError(f"Unexpected embedding shape: {getattr(result, 'shape', None)}")
    if not np.isfinite(result).all():
        raise AssertionError("Nonfinite embedding")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="localhost:8000")
    parser.add_argument("text", nargs="+", help="One or more quoted strings")
    args = parser.parse_args()
    with httpclient.InferenceServerClient(args.url) as client:
        result = infer(client, args.text)
    print(f"shape={result.shape}")
    print(result)


if __name__ == "__main__":
    main()
