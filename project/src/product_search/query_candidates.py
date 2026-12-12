"""Галерея кандидатов для ручного выбора запросов без запуска модели."""

import json
from collections import Counter
from html import escape
from pathlib import Path

from product_search.data import (
    METADATA_FILES, candidate_order, inspect_image, read_metadata, sha256, write_json,
)
from product_search.review import image_card


def review_candidates(
    root: Path, base: Path, output: Path, categories: list[int], per_category: int = 6,
) -> dict:
    root, base, output = Path(root), Path(base), Path(output)
    if output.exists():
        raise FileExistsError(f"Output exists: {output}")
    if not categories or len(set(categories)) != len(categories) or per_category < 1:
        raise ValueError("Specify distinct categories and a positive candidate count")
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    if sha256(base / "queries.json") != manifest["artifacts_sha256"]["queries.json"]:
        raise ValueError("Base query checksum mismatch")
    for name in METADATA_FILES:
        if sha256(root / name) != manifest["metadata_sha256"][name]:
            raise ValueError(f"Different metadata: {name}")
    queries = json.loads((base / "queries.json").read_text(encoding="utf-8"))
    counts = Counter(row["category_id"] for row in queries)
    if any(counts[category] != 1 for category in categories):
        raise ValueError("Each selected category must have exactly one current query")
    records = read_metadata(root)
    by_id = {row.image_id: row for row in records}
    old_products = {row["product_id"] for row in queries}
    blocked_pixels = set()
    for query in queries:
        actual = inspect_image(root, by_id[query["image_id"]])
        if any(query[key] != value for key, value in actual.items()):
            raise ValueError(f"Base query changed: {query['image_id']}")
        blocked_pixels.add(actual["pixel_sha256"])
    groups, _ = candidate_order(records, manifest["selection"]["seed"])
    candidates = {category: [] for category in sorted(categories)}
    for group in groups:
        category = group[0].category_id
        if category not in candidates or len(candidates[category]) >= per_category:
            continue
        if group[0].product_id in old_products:
            continue
        views, pixels = [], set(blocked_pixels)
        for record in group:
            row = inspect_image(root, record)
            if row["pixel_sha256"] not in pixels:
                views.append(row)
                pixels.add(row["pixel_sha256"])
        if len(views) >= 2:
            candidates[category].append({"product_id": group[0].product_id, "views": views})
            print(f"Category {category}: {len(candidates[category])}/{per_category} products", flush=True)
        if all(len(items) == per_category for items in candidates.values()):
            break
    if any(len(items) < per_category for items in candidates.values()):
        raise ValueError("Not enough candidate products; reduce --per-category")

    sections = []
    for category, products in candidates.items():
        current = next(row for row in queries if row["category_id"] == category)
        label = escape(Path(current["path"]).parts[0])
        sections.append(
            f"<section id='category-{category}'><h2>Категория {category}: {label}</h2>"
            "<details><summary>Текущий запрос, который заменяем</summary><div class='views'>"
            + image_card(root, current, "Текущий запрос") + "</div></details>"
        )
        for number, product in enumerate(products, start=1):
            sections.append(
                f"<article><h3>Вариант {number} · product_id: {product['product_id']}</h3>"
                "<p>Выбери одно фото как запрос, другое — как узнаваемый ответ. "
                "Остальные уникальные ракурсы этого товара также войдут в каталог.</p>"
                "<div class='views'>"
                + "".join(image_card(root, row, f"Фото {i}")
                          for i, row in enumerate(product["views"], start=1))
                + "</div></article>"
            )
        sections.append("</section>")
    html = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SOP — выбор новых запросов</title><style>
body{font:16px/1.5 system-ui,sans-serif;margin:24px auto;max-width:1400px;padding:0 20px;background:#f4f6f8;color:#162230}
article,details{background:white;padding:20px;margin:20px 0;border-radius:12px}
.views{display:flex;flex-wrap:wrap;gap:18px}figure{margin:0;width:300px}
img{width:100%;height:260px;object-fit:contain;background:#eef0f2}
figcaption{overflow-wrap:anywhere}small{color:#526171}h2{border-top:2px solid #aaa;padding-top:20px}
</style><h1>Выбор новых запросов</h1>
<p>Это кандидаты по разметке SOP, а не результаты поиска. Модель не запускалась.
Порядок фиксирован по seed; понятность фотографий оцениваешь ты.</p>
<p>Критерии: предмет достаточно полно виден, узнаётся на другом ракурсе,
совпадение определяется деталями товара, а не только фоном.
Одинаковый product_id — разметка датасета, не гарантия визуально понятной пары.</p>
<p>Для каждой категории запиши: category_id, image_id запроса, image_id ожидаемого
ответа и коротко — по каким деталям узнаётся товар. ID указаны под фото.
Если подходящей пары нет, сообщи об этом. Ничего выбирать обязательно не нужно.</p>
""" + "".join(sections) + "</html>"
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.html").write_text(html, encoding="utf-8")
    write_json(output / "candidates.json", {
        "schema_version": 1,
        "base_sha256": {name: sha256(base / name) for name in ("manifest.json", "queries.json")},
        "seed": manifest["selection"]["seed"],
        "selection": "SHA-256 product/query order; exclude current query products; unique pixels",
        "per_category": per_category,
        "categories": candidates,
        "report_sha256": sha256(output / "report.html"),
        "note": "Manual clarity review only; no embeddings or retrieval used; no queries replaced yet",
    })
    return {"categories": sorted(categories), "candidate_products": sum(map(len, candidates.values())),
            "report": str(output / "report.html"), "queries_changed": False}
