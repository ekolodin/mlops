import csv
import json

import pytest
from PIL import Image

from product_search.data import prepare
from product_search.review import review_data
from product_search.expand_catalog import expand_catalog

@pytest.fixture
def dataset(tmp_path):
    """Три товара, по четыре файла на каждый."""
    root = tmp_path / "sop"
    root.mkdir()

    header = "image_id class_id super_class_id path\n"
    train_rows = []
    test_rows =[]

    for product_id in range(1,4):
        folder = root / f"category_{product_id}"
        folder.mkdir()

        for view in range(4):
            image_id = (product_id - 1) * 4 + view + 1
            relative = f"category_{product_id}/{image_id}.png"

            # Четвёртый файл — точная копия первого по пикселям.
            unique_view = view if view < 3 else 0
            color = (product_id * 60, unique_view * 60, 100)
            Image.new("RGB", (16, 16), color).save(root / relative)

            row = (
                f"{image_id} {product_id} "
                f"{product_id} {relative}\n"
            )
            if product_id < 3:
                train_rows.append(row)
            else:
                test_rows.append(row)


    (root / "Ebay_train.txt").write_text(
        header + "".join(train_rows), encoding="utf-8"
    )
    (root / "Ebay_test.txt").write_text(
        header + "".join(test_rows), encoding="utf-8"
    )
    return root


def test_catalog_and_queries(dataset, tmp_path):
    """Запросы отделены, ответы правильные, точных дублей нет."""
    output = tmp_path / "prepared"

    manifest = prepare(
        dataset,
        output,
        catalog_size=5,
        query_count=2,
        seed=2026,
    )

    with (output / "catalog.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        catalog = list(csv.DictReader(stream))

    queries = json.loads(
        (output / "queries.json").read_text(encoding="utf-8")
    )

    assert len(catalog) == 5
    assert len(queries) == 2

    catalog_by_id = {
        int(row["image_id"]): row for row in catalog
    }
    query_ids = {row["image_id"] for row in queries}

    assert len(catalog_by_id) == 5
    assert len(query_ids) == 2
    assert query_ids.isdisjoint(catalog_by_id)

    # Все семь выбранных изображений различаются по пикселям.
    selected = catalog + queries
    assert len({row["pixel_sha256"] for row in selected}) == 7

    for row in selected:
        assert (dataset / row["path"]).is_file()

    for query in queries:
        expected = {
            int(row["image_id"])
            for row in catalog
            if int(row["product_id"]) == query["product_id"]
        }
        assert expected
        assert set(query["expected_image_ids"]) == expected

    assert manifest["counts"]["metadata_images"] == 12
    assert manifest["counts"]["catalog_images"] == 5
    assert manifest["counts"]["query_images"] == 2

def test_reproducibility(dataset, tmp_path):
    """Одинаковые данные и seed дают одинаковые файлы."""
    first = tmp_path / "first"
    second = tmp_path / "second"

    for output in (first, second):
        prepare(
            dataset,
            output,
            catalog_size=5,
            query_count=2,
            seed=2026,
        )

    for filename in ("catalog.csv", "queries.json", "manifest.json"):
        assert (first / filename).read_bytes() == (
            second / filename
        ).read_bytes()


def test_existing_output_is_preserved(dataset, tmp_path):
    """Повторный запуск не затирает существующий результат."""
    output = tmp_path / "existing"
    output.mkdir()
    marker = output / "keep.txt"
    marker.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError):
        prepare(
            dataset,
            output,
            catalog_size=5,
            query_count=2,
        )

    assert marker.read_text(encoding="utf-8") == "keep"


def test_review_report(dataset, tmp_path):
    prepared = tmp_path / "prepared"
    prepare(dataset, prepared, catalog_size=5, query_count=2)
    report = tmp_path / "review.html"

    result = review_data(dataset, prepared, report)

    assert result["verified_images"] == 7
    assert result["status"] == "passed"
    html = report.read_text(encoding="utf-8")
    assert html.count("<section>") == 2
    queries = json.loads((prepared / "queries.json").read_text(encoding="utf-8"))
    for query in queries:
        assert (dataset / query["path"]).resolve().as_uri() in html
        for identifier in query["expected_image_ids"]:
            assert f"image_id: {identifier} " in html


def test_expanded_catalog_keeps_queries_and_all_unique_views(dataset, tmp_path):
    base = tmp_path / "base"
    prepare(dataset, base, catalog_size=5, query_count=2)
    before = {name: (base / name).read_bytes() for name in (
        "catalog.csv", "queries.json", "manifest.json"
    )}
    output = tmp_path / "expanded"
    summary = expand_catalog(dataset, base, output)
    original_queries = json.loads(before["queries.json"])
    queries = json.loads((output / "queries.json").read_text(encoding="utf-8"))
    assert len(queries) == len(original_queries) == 2
    for old, new in zip(original_queries, queries, strict=True):
        for field in old:
            if field != "expected_image_ids":
                assert new[field] == old[field]
        assert set(old["expected_image_ids"]).issubset(new["expected_image_ids"])
        # Fixture: three different pixel arrays per product, one is a query.
        assert len(new["expected_image_ids"]) == 2
    assert summary["catalog_images"] == 5
    assert summary["query_product_views"] == 4
    # Also verify actual pixels, disjoint IDs and relevance using the public checker.
    assert review_data(dataset, output, tmp_path / "expanded.html")["status"] == "passed"
    for name, content in before.items():
        assert (base / name).read_bytes() == content
    repeat = tmp_path / "expanded-repeat"
    expand_catalog(dataset, base, repeat)
    for name in before:
        assert (output / name).read_bytes() == (repeat / name).read_bytes()


def test_resize_multiview_preserves_queries_and_catalog(dataset, tmp_path):
    base = tmp_path / "base"
    prepare(dataset, base, catalog_size=5, query_count=2)
    small = tmp_path / "small"
    expand_catalog(dataset, base, small)
    large = tmp_path / "large"
    summary = expand_catalog(dataset, small, large, catalog_size=7)
    assert summary["catalog_images"] == 7
    assert (small / "queries.json").read_bytes() == (large / "queries.json").read_bytes()
    with (small / "catalog.csv").open(encoding="utf-8", newline="") as stream:
        old_ids = {row["image_id"] for row in csv.DictReader(stream)}
    with (large / "catalog.csv").open(encoding="utf-8", newline="") as stream:
        new_ids = {row["image_id"] for row in csv.DictReader(stream)}
    assert old_ids < new_ids
    assert review_data(dataset, large, tmp_path / "large.html")["status"] == "passed"
    repeat = tmp_path / "repeat"
    expand_catalog(dataset, small, repeat, catalog_size=7)
    for name in ("catalog.csv", "queries.json", "manifest.json"):
        assert (large / name).read_bytes() == (repeat / name).read_bytes()


@pytest.mark.parametrize("size", [0, -1, 100])
def test_resize_rejects_impossible_size(dataset, tmp_path, size):
    base = tmp_path / "base"
    prepare(dataset, base, catalog_size=5, query_count=2)
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="catalog size"):
        expand_catalog(dataset, base, output, catalog_size=size)
    assert not output.exists()


def test_resize_rejects_insufficient_unique_images(dataset, tmp_path):
    base = tmp_path / "base"
    prepare(dataset, base, catalog_size=5, query_count=2)
    output = tmp_path / "invalid"
    # Twelve files, but only nine unique images, including two held-out queries.
    with pytest.raises(ValueError, match="Not enough distinct"):
        expand_catalog(dataset, base, output, catalog_size=8)
    assert not output.exists()


def test_expanded_catalog_does_not_silently_truncate_views(dataset, tmp_path):
    base = tmp_path / "base"
    prepare(dataset, base, catalog_size=1, query_count=1)
    output = tmp_path / "too-small"
    with pytest.raises(ValueError, match="slots"):
        expand_catalog(dataset, base, output)
    assert not output.exists()


def test_expanded_catalog_rejects_changed_query(dataset, tmp_path):
    base = tmp_path / "base"
    prepare(dataset, base, catalog_size=5, query_count=2)
    queries = json.loads((base / "queries.json").read_text(encoding="utf-8"))
    Image.new("RGB", (16, 16), "white").save(dataset / queries[0]["path"])
    with pytest.raises(ValueError, match="Query changed"):
        expand_catalog(dataset, base, tmp_path / "changed")


@pytest.mark.parametrize("target", ["catalog", "image"])
def test_review_rejects_changed_data(dataset, tmp_path, target):
    prepared = tmp_path / "prepared"
    prepare(dataset, prepared, catalog_size=5, query_count=2)
    if target == "catalog":
        with (prepared / "catalog.csv").open("a", encoding="utf-8") as stream:
            stream.write("changed\n")
        message = "Artifact checksum mismatch"
    else:
        queries = json.loads(
            (prepared / "queries.json").read_text(encoding="utf-8")
        )
        Image.new("RGB", (16, 16), (255, 255, 255)).save(
            dataset / queries[0]["path"]
        )
        message = "Image changed"

    report = tmp_path / "review.html"
    with pytest.raises(ValueError, match=message):
        review_data(dataset, prepared, report)
    assert not report.exists()
