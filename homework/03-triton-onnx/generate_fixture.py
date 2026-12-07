"""Create the deterministic synthetic JPEG and perf_analyzer JSON input."""

from __future__ import annotations

import argparse
import base64
import json
import struct
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent


def create_fixture(path: Path) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (320, 240), color=(30, 90, 145))
    draw = ImageDraw.Draw(image)
    draw.rectangle((24, 24, 180, 216), fill=(238, 180, 65))
    draw.ellipse((108, 52, 280, 224), fill=(74, 164, 120))
    draw.polygon(((40, 190), (156, 68), (272, 190)), fill=(196, 72, 83))
    draw.text((36, 32), "MLOps HW03", fill=(255, 255, 255))
    image.save(path, format="JPEG", quality=95, optimize=True)
    return path.read_bytes()


def write_perf_input(encoded: bytes, path: Path) -> None:
    # Triton PERF ANALYZER STRING tensors use a little-endian uint32 byte length prefix.
    string_tensor = struct.pack("<I", len(encoded)) + encoded
    payload = {
        "data": [
            {
                "IMAGE_BYTES": {
                    "content": {"b64": base64.b64encode(string_tensor).decode("ascii")},
                    "shape": [1],
                }
            }
        ]
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, default=ROOT / "fixtures" / "sample.jpg")
    parser.add_argument("--perf-input", type=Path, default=ROOT / "inputs.json")
    args = parser.parse_args()
    encoded = create_fixture(args.image)
    write_perf_input(encoded, args.perf_input)
    print(f"JPEG: {args.image} ({len(encoded)} bytes); perf input: {args.perf_input}")


if __name__ == "__main__":
    main()
