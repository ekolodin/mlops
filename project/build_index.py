"""Encode a Stanford Online Products catalog and save an exact FAISS index."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import faiss
import numpy as np
import torch

from embeddings import EMBEDDING_DIM, MODEL_REVISION, ImageEmbedder
from prepare_splits import read_photos


def save_index(index: faiss.Index, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        temporary_index = Path(staging) / "catalog.faiss"
        faiss.write_index(index, str(temporary_index))
        temporary_index.replace(output)


def build_index(
    catalog: Path,
    dataset_dir: Path,
    output: Path,
    batch_size: int,
    checkpoint_every: int = 0,
    device: str = "cpu",
) -> None:
    photos = read_photos(catalog)
    if len(photos) < 5:
        raise ValueError("The catalog must contain at least five photos")

    index = faiss.IndexIDMap2(faiss.IndexFlatIP(EMBEDDING_DIM))
    checkpoint = None
    if checkpoint_every:
        fingerprint = hashlib.sha256(catalog.read_bytes())
        fingerprint.update(f"{MODEL_REVISION}\n{batch_size}\n{dataset_dir.resolve()}".encode())
        if device != "cpu":
            fingerprint.update(f"\n{device}".encode())
        checkpoint = output.with_name(f".{output.name}.{fingerprint.hexdigest()[:16]}.partial")
        if checkpoint.exists():
            index = faiss.read_index(str(checkpoint))
            saved_ids = faiss.vector_to_array(index.id_map) if isinstance(index, faiss.IndexIDMap2) else []
            expected_ids = [photo.image_id for photo in photos[:index.ntotal]]
            if (
                not isinstance(index, faiss.IndexIDMap2)
                or not isinstance(faiss.downcast_index(index.index), faiss.IndexFlatIP)
                or index.d != EMBEDDING_DIM
                or not np.array_equal(saved_ids, expected_ids)
            ):
                raise ValueError(f"Invalid index checkpoint: {checkpoint}")
            print(f"Resuming from {index.ntotal:,}/{len(photos):,} photos", flush=True)

    embedder = ImageEmbedder(device=device)
    last_saved_count = index.ntotal
    started = perf_counter()
    for batch_number, start in enumerate(range(index.ntotal, len(photos), batch_size), start=1):
        batch = photos[start : start + batch_size]
        vectors = embedder.embed([dataset_dir / photo.path for photo in batch])
        ids = np.asarray([photo.image_id for photo in batch], dtype=np.int64)
        index.add_with_ids(vectors, ids)
        if batch_number % 25 == 0 or index.ntotal == len(photos):
            print(f"Indexed {index.ntotal:,}/{len(photos):,} photos", flush=True)
        if checkpoint is not None and index.ntotal - last_saved_count >= checkpoint_every:
            save_index(index, checkpoint)
            last_saved_count = index.ntotal
    print(f"Encoding and indexing: {perf_counter() - started:.2f} s")

    save_index(index, output)
    if checkpoint is not None:
        checkpoint.unlink(missing_ok=True)

    unique_ids = np.unique(faiss.vector_to_array(index.id_map)).size
    print(f"Vectors: {index.ntotal:,} | Dimension: {index.d} | Unique IDs: {unique_ids:,}")
    print(f"Saved {output} ({output.stat().st_size:,} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, help="Number of CPU threads for PyTorch operations")
    parser.add_argument(
        "--checkpoint-every", type=int, default=0, help="Save progress after this many additional photos"
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.checkpoint_every < 0:
        parser.error("--checkpoint-every must be nonnegative")
    if args.threads is not None:
        if args.threads < 1:
            parser.error("--threads must be positive")
        torch.set_num_threads(args.threads)
        print(f"PyTorch CPU threads: {torch.get_num_threads()}", flush=True)

    try:
        build_index(
            args.catalog, args.dataset_dir, args.output, args.batch_size,
            checkpoint_every=args.checkpoint_every, device=args.device,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
