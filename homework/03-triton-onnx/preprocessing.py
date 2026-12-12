"""Identical preprocessing in the Python backend and local ONNX reference."""

from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

SEQ_LEN = 128


class TextPreprocessor:
    def __init__(self, tokenizer_dir):
        self.tokenizer = Tokenizer.from_file(str(Path(tokenizer_dir) / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=SEQ_LEN)
        pad_id = self.tokenizer.token_to_id("[PAD]")
        if pad_id is None:
            raise ValueError("Tokenizer has no [PAD] token")
        self.tokenizer.enable_padding(length=SEQ_LEN, pad_id=pad_id, pad_token="[PAD]")

    def __call__(self, texts):
        if not texts or not all(isinstance(text, str) for text in texts):
            raise ValueError("Expected a nonempty list of strings")
        encoded = self.tokenizer.encode_batch(texts, add_special_tokens=True)
        return {
            "TOKEN_IDS": np.asarray([item.ids for item in encoded], dtype=np.int64),
            "ATTENTION_MASK": np.asarray([item.attention_mask for item in encoded], dtype=np.int64),
        }
