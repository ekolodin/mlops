"""Download only the pinned PyTorch weights, config and tokenizer."""

import json

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from settings import MODEL_DIR, MODEL_ID, REVISION, TOKENIZER_DIR


def main():
    snapshot_download(
        repo_id=MODEL_ID,
        revision=REVISION,
        local_dir=MODEL_DIR,
        allow_patterns=[
            "config.json", "model.safetensors", "tokenizer.json",
            "tokenizer_config.json", "special_tokens_map.json", "vocab.txt",
            "sentence_bert_config.json", "1_Pooling/config.json", "modules.json",
        ],
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(TOKENIZER_DIR)
    provenance = {"model_id": MODEL_ID, "revision": REVISION}
    (MODEL_DIR / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Downloaded {MODEL_ID}@{REVISION} to {MODEL_DIR}")


if __name__ == "__main__":
    main()
