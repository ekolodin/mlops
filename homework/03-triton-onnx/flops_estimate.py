import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from thop import profile

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
base = AutoModel.from_pretrained(MODEL_NAME).eval()


class EmbeddingModel(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        last = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        summed = (last * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts


wrapper = EmbeddingModel(base).eval()

text = "single sample for thop profiling"
enc = tokenizer(text, return_tensors="pt", padding="max_length", truncation=True, max_length=64)
input_ids = enc["input_ids"]
attention_mask = enc["attention_mask"]

print("input_ids shape:", tuple(input_ids.shape))
print("attention_mask shape:", tuple(attention_mask.shape))

with torch.no_grad():
    macs, params = profile(wrapper, inputs=(input_ids, attention_mask), verbose=False)

print(f"MACs   = {macs:,.0f}")
print(f"FLOPs  = {2*macs:,.0f}   (1 MAC = 2 FLOP)")
print(f"Params = {params:,.0f}")