"""MiniLM + attention-mask mean pooling + L2 normalization, FP32."""

import json

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel

from settings import MODEL_DIR, MODEL_ID, REVISION


class SentenceEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        provenance = json.loads((MODEL_DIR / "provenance.json").read_text())
        if provenance != {"model_id": MODEL_ID, "revision": REVISION}:
            raise ValueError("Wrong model revision. Run download_model.py again.")
        self.backbone = AutoModel.from_pretrained(
            MODEL_DIR, local_files_only=True,
            attn_implementation="eager", add_pooling_layer=False,
        )

    def forward(self, token_ids, attention_mask):
        hidden = self.backbone(
            input_ids=token_ids, attention_mask=attention_mask,
            return_dict=False,
        )[0]
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return F.normalize(mean, p=2, dim=1, eps=1e-12)
