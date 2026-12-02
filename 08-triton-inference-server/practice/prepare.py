"""Скачать граф зрительного энкодера SigLIP 2 и его внешние веса."""

import hashlib
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

REVISION = "9972fc099dcb1df245254ac83909cc713f5731f8"
BASE_URL = f"https://huggingface.co/upshift/siglip2-base-patch32-256-onnx/resolve/{REVISION}"
MODEL_DIR = Path(__file__).parent / "models/embedder-onnx/1"
FILES = {
    "vision_model.onnx": "5065bda8684ed5b46f5f398c9675dbf165f985c165736e57f77f829df7125bf5",
    "vision_model.onnx_data": "baf48f90ae5d79aa8df0e79322cb878ed8f88bacb03ce44053e896ea18d1fb96",
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(name, checksum):
    """Положить в каталог версии только целый файл с ожидаемой контрольной суммой."""
    target = MODEL_DIR / name
    if target.exists() and sha256(target) == checksum:
        print(f"{name} уже загружен")
        return
    with NamedTemporaryFile(dir=MODEL_DIR, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        subprocess.run(["curl", "-fL", "--retry", "3", "-o", temporary, f"{BASE_URL}/{name}"], check=True)
        if sha256(temporary) != checksum:
            raise ValueError(f"{name}: контрольная сумма не совпала. Повторите загрузку.")
        temporary.chmod(0o644)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for filename, digest in FILES.items():
        download(filename, digest)
