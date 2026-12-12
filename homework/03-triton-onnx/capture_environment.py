"""Record actual host and dependency versions alongside measured results."""

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
from datetime import datetime, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("report/export_environment.json"))
    args = parser.parse_args()
    packages = [
        "torch", "numpy", "transformers", "tokenizers", "huggingface-hub", "onnx",
        "onnxscript", "onnx-ir", "onnxruntime", "ultralytics-thop", "tritonclient",
    ]
    cpu_model = platform.processor() or "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu_model = line.partition(":")[2].strip()
                break
    except OSError:
        pass
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    quota = None
    try:
        quota = Path("/sys/fs/cgroup/cpu.max").read_text().strip()
    except OSError:
        pass
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "platform": platform.platform(),
        "cpu_model": cpu_model, "logical_cpus_visible": os.cpu_count(),
        "cpu_max": quota, "device": "CPU", "versions": versions,
        "docker_cli_available": shutil.which("docker") is not None,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
