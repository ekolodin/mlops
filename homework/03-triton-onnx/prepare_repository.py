from pathlib import Path
from shutil import copyfile

from transformers import AutoTokenizer

from export import MODEL_NAME, REVISION, MAX_LENGTH, ONNX_PATH


MODEL_REPOSITORY = Path("model_repository")


def prepare_encoder():
    """Копирует ONNX-модель в репозиторий Triton."""

    encoder_dir = MODEL_REPOSITORY / "encoder" / "1"
    encoder_dir.mkdir(parents=True, exist_ok=True)

    copyfile(
        ONNX_PATH,
        encoder_dir / "model.onnx"
    )

    print("ONNX-модель подготовлена")


def prepare_tokenizer():
    """Сохраняет токенизатор для Python Backend."""

    preprocessing_dir = MODEL_REPOSITORY / "preprocessing" / "1"
    preprocessing_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        revision=REVISION
    )

    backend = tokenizer.backend_tokenizer

    backend.enable_truncation(
        max_length=MAX_LENGTH
    )

    backend.enable_padding(
        length=MAX_LENGTH,
        pad_id=tokenizer.pad_token_id,
        pad_token=tokenizer.pad_token
    )

    backend.save(
        str(preprocessing_dir / "tokenizer.json")
    )

    print("Токенизатор подготовлен")


def main():
    prepare_encoder()
    prepare_tokenizer()


if __name__ == "__main__":
    main()