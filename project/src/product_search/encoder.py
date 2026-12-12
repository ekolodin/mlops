"""Общий кодировщик фотографий для каталога и запросов."""

import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

MODEL_ID = "facebook/dinov2-small"
# Fixed commit prefix, not a moving branch. The full SHA is saved after download.
MODEL_REVISION = "ed25f3a"


def load_rgb(path: Path, expected_sha256: str | None = None) -> Image.Image:
    """Читает фото, проверяет хеш при наличии и возвращает RGB с учётом EXIF."""
    raw = Path(path).read_bytes()
    if expected_sha256 is not None:
        if hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise ValueError(f"Image checksum mismatch: {path}")
    with Image.open(BytesIO(raw)) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """Нормирует векторы в float32, отклоняя нулевые и нечисловые значения."""
    result = np.asarray(vectors, dtype=np.float32)
    if result.ndim != 2 or 0 in result.shape:
        raise ValueError("Expected a non-empty [batch, dimension] embedding matrix")
    if not np.isfinite(result).all():
        raise ValueError("Embedding contains NaN or infinity")
    norms = np.linalg.norm(result, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 1e-12).any():
        raise ValueError("Embedding has zero or invalid length")
    return np.ascontiguousarray(result / norms, dtype=np.float32)


class ImageEncoder:
    """CLS-эмбеддинги DINOv2 в FP32 с L2-нормализацией, без обучения."""

    def __init__(self, model, processor, identity: dict, device: str = "cpu"):
        import torch

        if device not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda")
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA unavailable: install CUDA-enabled PyTorch and check the driver")
        self.device = device
        if device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.model = model.to(device=device, dtype=torch.float32).eval()
        self.processor = processor
        self.dimension = int(model.config.hidden_size)
        self.identity = identity

    @classmethod
    def from_pretrained(cls, cache_dir: Path = Path(".cache/huggingface"), device: str = "cpu"):
        from huggingface_hub import snapshot_download
        from transformers import BitImageProcessor, Dinov2Model

        snapshot = Path(snapshot_download(
            repo_id=MODEL_ID,
            revision=MODEL_REVISION,
            cache_dir=str(cache_dir),
            allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"],
        ))
        revision = snapshot.name
        if len(revision) != 40 or not revision.startswith(MODEL_REVISION):
            raise ValueError(f"Unexpected model revision: {revision}")
        processor = BitImageProcessor.from_pretrained(snapshot, local_files_only=True)
        model = Dinov2Model.from_pretrained(
            snapshot, local_files_only=True, use_safetensors=True,
            attn_implementation="eager",
        )
        if model.config.hidden_size != 384:
            raise ValueError("Expected 384-dimensional DINOv2-small features")
        return cls(model, processor, {"model_id": MODEL_ID, "revision": revision}, device=device)

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        """Кодирует партию фотографий, сохраняя порядок и отключая градиенты."""
        import torch

        if not images:
            raise ValueError("Image batch must not be empty")
        inputs = self.processor(images=images, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            features = self.model(**inputs).last_hidden_state[:, 0, :]
        if tuple(features.shape) != (len(images), self.dimension):
            raise ValueError(f"Unexpected embedding shape: {tuple(features.shape)}")
        return normalize_vectors(features.cpu().numpy())

    def description(self) -> dict:
        return {
            **self.identity,
            "dimension": self.dimension,
            "dtype": "float32",
            "device": self.device,
            "pooling": "last_hidden_state[:, 0, :] (CLS)",
            "normalization": "L2 per image",
            "similarity": "inner product of unit vectors equals cosine similarity",
            "image_loading": "EXIF transpose, then RGB",
            "processor_class": type(self.processor).__name__,
            "processor_config": self.processor.to_dict(),
            "attention": "eager",
        }
