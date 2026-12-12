"""Проверки на маленькой случайной DINOv2 без скачивания весов."""

import copy

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import BitImageProcessor, Dinov2Config, Dinov2Model

from product_search.data import sha256
from product_search.embeddings import encode_rows
from product_search.encoder import ImageEncoder, load_rgb, normalize_vectors


@pytest.fixture
def encoder():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = Dinov2Model(Dinov2Config(
            image_size=28,
            patch_size=14,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            mlp_ratio=2,
        ))
    processor = BitImageProcessor(
        size={"shortest_edge": 32},
        crop_size={"height": 28, "width": 28},
    )
    try:
        yield ImageEncoder(model, processor, {"model_id": "test-only-random-model"})
    finally:
        torch.set_num_threads(previous_threads)


def test_normalization_has_known_result_and_preserves_input():
    source = np.array([[3.0, 4.0], [-5.0, 0.0]], dtype=np.float64)
    original = source.copy()
    actual = normalize_vectors(source)
    np.testing.assert_allclose(actual, [[0.6, 0.8], [-1.0, 0.0]], atol=1e-7)
    np.testing.assert_array_equal(source, original)
    assert actual.dtype == np.float32
    assert actual.flags.c_contiguous


def test_cuda_unavailable_is_reported(encoder, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA unavailable"):
        ImageEncoder(encoder.model, encoder.processor, encoder.identity, device="cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_cuda_embeddings_match_cpu_and_single_batch(encoder):
    gpu = ImageEncoder(copy.deepcopy(encoder.model), encoder.processor, encoder.identity, device="cuda")
    images = [Image.new("RGB", (40, 30), "red"), Image.new("RGB", (30, 40), "blue")]
    try:
        cpu = encoder.encode_images(images)
        batch = gpu.encode_images(images)
        single = np.concatenate([gpu.encode_images([image]) for image in images])
    finally:
        for image in images:
            image.close()
    assert next(gpu.model.parameters()).is_cuda
    assert gpu.description()["device"] == "cuda"
    assert batch.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(batch, axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(batch, cpu, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(batch, single, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("values", [
    [[0, 0]], [[np.nan, 1]], [[np.inf, 1]], [1, 2],
])
def test_invalid_vectors_are_rejected(values):
    with pytest.raises(ValueError):
        normalize_vectors(np.array(values))


def test_changed_image_is_rejected(tmp_path):
    path = tmp_path / "image.png"
    Image.new("RGB", (16, 16), "red").save(path)
    original_hash = sha256(path)
    Image.new("RGB", (16, 16), "blue").save(path)
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_rgb(path, original_hash)


def test_batch_and_single_image_embeddings_agree(encoder):
    images = [
        Image.new("RGB", (40, 30), "red"),
        Image.new("RGB", (30, 40), "blue"),
    ]
    try:
        batched = encoder.encode_images(images)
        single = np.concatenate([encoder.encode_images([image]) for image in images])
    finally:
        for image in images:
            image.close()
    assert batched.shape == (2, 16)
    assert not encoder.model.training
    np.testing.assert_allclose(batched, single, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(batched, axis=1), 1, atol=1e-6)


def test_saved_rows_keep_ids_and_last_partial_batch(encoder, tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    output = tmp_path / "vectors"
    output.mkdir()
    rows = []
    for image_id, color in zip([90, 3, 17], ["red", "blue", "green"], strict=True):
        path = root / f"{image_id}.png"
        Image.new("RGB", (32, 32), color).save(path)
        rows.append({"image_id": image_id, "path": path.name, "sha256": sha256(path)})
    result = encode_rows(root, rows, encoder, output, "catalog", batch_size=2)
    vectors = np.load(output / "catalog_embeddings.npy", allow_pickle=False)
    ids = np.load(output / "catalog_ids.npy", allow_pickle=False)
    np.testing.assert_array_equal(ids, [90, 3, 17])
    assert ids.dtype == np.int64
    assert vectors.dtype == np.float32
    assert vectors.shape == (3, 16)
    assert result["unique_ids"] == 3
    for index, row in enumerate(rows):
        image = load_rgb(root / row["path"])
        try:
            expected = encoder.encode_images([image])[0]
        finally:
            image.close()
        np.testing.assert_allclose(vectors[index], expected, rtol=1e-5, atol=1e-5)
    for name, checksum in result["files_sha256"].items():
        assert sha256(output / name) == checksum
