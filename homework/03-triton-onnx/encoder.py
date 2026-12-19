"""MobileNetV3 Small feature encoder with weights pinned to a HF revision."""

from __future__ import annotations

from pathlib import Path

import timm
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import nn

from settings import MODEL_ID, MODEL_REVISION, TIMM_MODEL_NAME


class EmbeddingEncoder(nn.Module):
    """Return the 1024-dimensional pooled feature vector before classification."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        feature_map = self.backbone.forward_features(pixels)
        return self.backbone.forward_head(feature_map, pre_logits=True)


def load_encoder(cache_dir: str | Path | None = None) -> tuple[EmbeddingEncoder, nn.Module]:
    """Load exact Hugging Face weights and return (embedding model, backbone)."""
    weight_path = hf_hub_download(
        repo_id=MODEL_ID,
        filename="model.safetensors",
        revision=MODEL_REVISION,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
    )
    backbone = timm.create_model(TIMM_MODEL_NAME, pretrained=False)
    state = load_file(weight_path, device="cpu")
    backbone.load_state_dict(state, strict=True)
    encoder = EmbeddingEncoder(backbone).eval()
    return encoder, backbone
