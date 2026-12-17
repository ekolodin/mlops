import argparse
import json
from urllib.request import Request, urlopen

import numpy as np


DEFAULT_URL = "http://127.0.0.1:8501"


def infer(texts, url=DEFAULT_URL):
    payload = {
        "inputs": [{"name": "TEXT", "shape": [len(texts), 1], "datatype": "BYTES", "data": texts}],
        "outputs": [{"name": "EMBEDDING"}],
    }
    request = Request(
        f"{url.rstrip('/')}/v2/models/ensemble/infer",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=30) as response:
        output, = json.load(response)["outputs"]
    if output["name"] != "EMBEDDING" or output["datatype"] != "FP32":
        raise ValueError(f"Unexpected output: {output['name']} {output['datatype']}")
    return np.asarray(output["data"], dtype=np.float32).reshape(output["shape"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("text", nargs="+")
    parser.add_argument("--url", default=DEFAULT_URL)
    args = parser.parse_args()
    result = infer(args.text, args.url)
    print(json.dumps({"shape": result.shape, "embedding": result.tolist()}))


if __name__ == "__main__":
    main()
