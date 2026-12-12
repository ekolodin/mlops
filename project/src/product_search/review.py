"""Проверка данных и HTML-отчёт с запросами и ожидаемыми ответами."""

import csv
import json
from html import escape
from pathlib import Path

from product_search.data import METADATA_FILES, Record, inspect_image, sha256
from product_search.download import image_path


def review_data(root: Path, prepared: Path, output: Path) -> dict:
    """Проверяет данные и создаёт отчёт с ожидаемыми ответами.

    Изображения доступны по локальным абсолютным путям.
    """
    root, prepared, output = Path(root), Path(prepared), Path(output)
    if output.exists():
        raise FileExistsError(f"Report already exists: {output}")
    manifest = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))
    for name in ("catalog.csv", "queries.json"):
        if sha256(prepared / name) != manifest["artifacts_sha256"][name]:
            raise ValueError(f"Artifact checksum mismatch: {name}")
    for name in METADATA_FILES:
        if sha256(root / name) != manifest["metadata_sha256"][name]:
            raise ValueError(f"Metadata checksum mismatch: {name}")

    with (prepared / "catalog.csv").open(encoding="utf-8", newline="") as stream:
        catalog = list(csv.DictReader(stream))
    queries = json.loads((prepared / "queries.json").read_text(encoding="utf-8"))
    for row in catalog + queries:
        for field in ("image_id", "product_id", "category_id", "width", "height"):
            row[field] = int(row[field])
    if len(catalog) != manifest["selection"]["catalog_size"]:
        raise ValueError("Unexpected catalog size")
    if len(queries) != manifest["selection"]["query_count"]:
        raise ValueError("Unexpected query count")
    if not catalog or not queries:
        raise ValueError("Catalog and queries must not be empty")

    seen_ids, seen_paths, seen_pixels = set(), set(), set()
    for position, row in enumerate(catalog + queries, start=1):
        record = Record(
            row["image_id"], row["product_id"], row["category_id"],
            row["path"], row["original_split"],
        )
        actual = inspect_image(root, record)
        for field in ("sha256", "pixel_sha256", "width", "height"):
            if actual[field] != row[field]:
                raise ValueError(f"Image changed: {row['path']} ({field})")
        for seen, value, label in (
            (seen_ids, row["image_id"], "image ID"),
            (seen_paths, row["path"], "path"),
            (seen_pixels, actual["pixel_sha256"], "decoded pixels"),
        ):
            if value in seen:
                raise ValueError(f"Repeated {label} across catalog/queries: {value}")
            seen.add(value)
        if position % 1000 == 0:
            print(f"Verified images: {position}/{len(catalog) + len(queries)}", flush=True)

    by_id = {row["image_id"]: row for row in catalog}
    sections = []
    for query in queries:
        expected = {
            row["image_id"] for row in catalog
            if row["product_id"] == query["product_id"]
        }
        listed = query["expected_image_ids"]
        if not expected or set(listed) != expected or len(listed) != len(expected):
            raise ValueError(f"Incorrect expected answers for query {query['image_id']}")
        cards = [image_card(root, query, "Запрос — отсутствует в каталоге")]
        cards.extend(
            image_card(root, by_id[identifier], "Ожидаемый ответ из каталога")
            for identifier in sorted(expected)
        )
        sections.append(
            f"<section><h2>Товар {query['product_id']} · "
            f"категория {query['category_id']}</h2>"
            f"<div class='pair'>{''.join(cards)}</div></section>"
        )

    summary = {"catalog_images": len(catalog), "query_images": len(queries),
               "verified_images": len(seen_ids), "status": "passed"}
    html = """<!doctype html>
<html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SOP — проверка запросов</title>
<style>
body {font:16px/1.5 system-ui,sans-serif;max-width:1200px;margin:32px auto;
      padding:0 20px;background:#f4f6f8;color:#162230}
section {background:white;padding:20px;margin:24px 0;border-radius:12px}
.pair {display:flex;flex-wrap:wrap;gap:20px}
figure {margin:0;flex:1 1 280px;max-width:480px}
img {width:100%;height:300px;object-fit:contain;background:#eef0f2}
figcaption {overflow-wrap:anywhere} small {color:#526171}
</style><h1>Проверка запросов Stanford Online Products</h1>
<p>Это заранее известные ответы по ID товара, а не результаты поиска модели.</p>
<p>Сравните предмет, ракурс, фон и детализацию. Одинаковый товар может быть
снят целиком или крупным планом. Не отбирайте примеры по будущему успеху поиска.</p>
"""
    html += (
        f"<p>Проверено: {len(catalog)} снимков каталога и {len(queries)} запросов. "
        "Файлы и контрольные суммы совпадают; ID и точные пиксельные дубли "
        "не пересекаются; у каждого запроса есть правильный ответ.</p>"
        + "".join(sections) + "</html>"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(html)
    return summary


def image_card(root: Path, row: dict, label: str) -> str:
    uri = escape(image_path(root, row["path"]).as_uri(), quote=True)
    return (
        f"<figure><img src='{uri}' alt='{escape(label, quote=True)}'>"
        f"<figcaption><strong>{escape(label)}</strong><br>"
        f"image_id: {row['image_id']} · product_id: {row['product_id']}<br>"
        f"<small>{escape(row['path'])}</small></figcaption></figure>"
    )
