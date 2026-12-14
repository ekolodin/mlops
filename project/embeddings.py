"""Shared DINOv2 image encoder for catalog indexing and client queries."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image
from transformers import AutoImageProcessor, Dinov2Model


MODEL_ID = "facebook/dinov2-small"
MODEL_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
EMBEDDING_DIM = 384


class ImageEmbedder:
    def __init__(self, device: str = "cpu") -> None:
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Check the GPU driver and PyTorch installation.")

        self.processor = AutoImageProcessor.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, use_fast=False
        )
        self.model = Dinov2Model.from_pretrained(
            MODEL_ID,
            revision=MODEL_REVISION,
            use_safetensors=True,
            dtype=torch.float32,
            attn_implementation="sdpa",
        ).to(self.device).eval()

    @torch.inference_mode()
    def embed(self, paths: Sequence[str | Path]) -> NDArray[np.float32]:
        """Return unit-length vectors in input order with shape (len(paths), 384)."""
        if not paths:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))

        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        embeddings = self.model(**inputs).last_hidden_state[:, 0, :]
        norms = torch.linalg.vector_norm(embeddings, dim=1, keepdim=True)
        if not torch.all(torch.isfinite(norms) & (norms > 0)):
            raise RuntimeError("DINOv2 returned an invalid embedding norm")
        return (embeddings / norms).cpu().contiguous().numpy()
