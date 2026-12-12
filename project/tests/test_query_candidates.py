"""Проверки галереи и замены запросов без изменения исходных данных."""

import json

import pytest
from PIL import Image

from product_search.data import prepare, sha256, write_json
from product_search.expand_catalog import expand_catalog
from product_search.query_candidates import review_candidates
from product_search.review import review_data


def test_candidates_are_reproducible_and_do_not_replace_queries(tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    header = "image_id class_id super_class_id path\n"
    lines = []
    for product in range(1, 4):
        for view in range(3):
            identifier = product * 10 + view
            path = f"{identifier}.png"
            # Third view is an exact copy of the first.
            Image.new("RGB", (16, 16), (product * 50, (view % 2) * 60, 0)).save(root / path)
            lines.append(f"{identifier} {product} 2 {path}\n")
    (root / "Ebay_train.txt").write_text(header + "".join(lines), encoding="utf-8")
    (root / "Ebay_test.txt").write_text(header, encoding="utf-8")
    base = tmp_path / "base"
    prepare(root, base, catalog_size=3, query_count=1)
    before = {name: (base / name).read_bytes() for name in (
        "catalog.csv", "queries.json", "manifest.json",
    )}
    old = json.loads(before["queries.json"])[0]
    first, second = tmp_path / "first", tmp_path / "second"
    for output in (first, second):
        summary = review_candidates(root, base, output, [2], per_category=2)
        assert summary["queries_changed"] is False
        assert summary["candidate_products"] == 2
    for name in ("candidates.json", "report.html"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    products = json.loads((first / "candidates.json").read_text(encoding="utf-8"))["categories"]["2"]
    html = (first / "report.html").read_text(encoding="utf-8")
    for product in products:
        assert product["product_id"] != old["product_id"]
        assert len(product["views"]) == 2
        assert len({row["pixel_sha256"] for row in product["views"]}) == 2
        for row in product["views"]:
            assert (root / row["path"]).resolve().as_uri() in html
            assert f"image_id: {row['image_id']}" in html
    for name, content in before.items():
        assert (base / name).read_bytes() == content
    with pytest.raises(FileExistsError):
        review_candidates(root, base, first, [2], per_category=2)
    with pytest.raises(ValueError, match="exactly one"):
        review_candidates(root, base, tmp_path / "unknown", [9], per_category=2)

    chosen = products[0]["views"]
    plan = {
        "base_queries_sha256": sha256(base / "queries.json"),
        "replacements": [{"category_id": 2, "query": chosen[0],
                          "expected_views": chosen[1:], "reason": "Same product, reviewed views"}],
    }
    selection = tmp_path / "selection.json"
    write_json(selection, plan)
    output = tmp_path / "replaced"
    expand_catalog(root, base, output, catalog_size=5, query_selection=selection)
    new_queries = json.loads((output / "queries.json").read_text(encoding="utf-8"))
    assert new_queries[0]["image_id"] == chosen[0]["image_id"]
    assert chosen[1]["image_id"] in new_queries[0]["expected_image_ids"]
    assert review_data(root, output, tmp_path / "replaced.html")["status"] == "passed"
    for name, content in before.items():
        assert (base / name).read_bytes() == content
    repeat = tmp_path / "replaced-repeat"
    expand_catalog(root, base, repeat, catalog_size=5, query_selection=selection)
    for name in before:
        assert (output / name).read_bytes() == (repeat / name).read_bytes()
    plan["replacements"][0]["expected_views"] = [chosen[0]]
    write_json(selection, plan)
    with pytest.raises(ValueError, match="distinct pixels"):
        expand_catalog(root, base, tmp_path / "leak", query_selection=selection)
    plan["base_queries_sha256"] = "incorrect"
    write_json(selection, plan)
    with pytest.raises(ValueError, match="different base queries"):
        expand_catalog(root, base, tmp_path / "wrong-base", query_selection=selection)
