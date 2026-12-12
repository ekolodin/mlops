"""Fail before publishing if any required live result is absent or stale."""

import hashlib
import json

from settings import ONNX_PATH, ROOT


def main():
    report = ROOT / "report"
    required = [
        "export_metrics.json", "thop_metrics.json", "roofline.csv", "local_metrics.json",
        "ready.txt", "sanity_metrics.json", "results.csv", "performance_metrics.json",
        "benchmark_environment.json", "triton.log", "README.md",
    ]
    missing = [str(report / name) for name in required if not (report / name).is_file()]
    if missing:
        raise SystemExit("Not ready for submission; run scripts/run_all.sh. Missing:\n" + "\n".join(missing))
    export = json.loads((report / "export_metrics.json").read_text())
    sanity = json.loads((report / "sanity_metrics.json").read_text())
    perf = json.loads((report / "performance_metrics.json").read_text())
    actual_hash = hashlib.sha256(ONNX_PATH.read_bytes()).hexdigest()
    if any(record.get("onnx_sha256") != actual_hash for record in (export, sanity, perf)):
        raise SystemExit("ONNX changed after verification. Rerun scripts/run_all.sh.")
    for record in (export, sanity):
        if [item["batch"] for item in record["checks"]] != [1, 4]:
            raise SystemExit("B=1 and B=4 checks are required")
    if [r["concurrency"] for r in perf["results"]] != [1, 4]:
        raise SystemExit("Concurrency=1 and concurrency=4 measurements are required")
    for name, digest in perf["config_sha256"].items():
        if hashlib.sha256((ROOT / "model_repository" / name / "config.pbtxt").read_bytes()).hexdigest() != digest:
            raise SystemExit("Triton configuration changed after measurement. Rerun benchmark.sh.")
    if hashlib.sha256((ROOT / "inputs.json").read_bytes()).hexdigest() != perf["request_sha256"]:
        raise SystemExit("Input changed after measurement. Rerun benchmark.sh.")
    print("All four stages have result files for the current model, config and input.")


if __name__ == "__main__":
    main()
