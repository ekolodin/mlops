"""Read the actual perf_analyzer CSV (p95 latency is in microseconds)."""

import csv
import hashlib
import json
import math

from settings import ONNX_PATH, ROOT


def main():
    path = ROOT / "report" / "results.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, skipinitialspace=True))
    results = []
    for row in rows:
        # 25.08 report_writer.cc writes percentile_latency_ns / 1000 to CSV.
        clean = {k.strip(): v.strip() for k, v in row.items()}
        concurrency = int(clean["Concurrency"])
        throughput = float(clean["Inferences/Second"])
        p95 = float(clean["p95 latency"]) / 1000
        if not (math.isfinite(throughput) and throughput > 0 and math.isfinite(p95) and p95 > 0):
            raise ValueError(f"Invalid measurements: {clean}")
        results.append({"concurrency": concurrency, "objects_per_second": throughput, "client_p95_ms": p95})
    results.sort(key=lambda x: x["concurrency"])
    if [r["concurrency"] for r in results] != [1, 4]:
        raise ValueError("CSV must contain exactly the concurrency=1 and concurrency=4 experiments")
    recorded = {
        "batch_size": 1, "model": "ensemble", "instances_per_backend": 1,
        "onnx_sha256": hashlib.sha256(ONNX_PATH.read_bytes()).hexdigest(),
        "dynamic_batching": False, "onnx_threads": {"intra_op": 2, "inter_op": 1},
        "request_sha256": hashlib.sha256((ROOT / "inputs.json").read_bytes()).hexdigest(),
        "config_sha256": {name: hashlib.sha256((ROOT / "model_repository" / name / "config.pbtxt").read_bytes()).hexdigest()
                          for name in ("text_preprocess", "text_encoder", "ensemble")},
        "results": results,
    }
    (ROOT / "report" / "performance_metrics.json").write_text(json.dumps(recorded, indent=2) + "\n")
    print(json.dumps(recorded, indent=2))


if __name__ == "__main__":
    main()
