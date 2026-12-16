import json
from pathlib import Path

from datasets import load_dataset

limit = 100_000
rows = load_dataset(
    "sentence-transformers/agnews",
    "pair",
    split="train",
    streaming=True,
    revision="e8a1e3d19a3c0c6da937ceaebc94a120b5003b9d",
)

catalog = []
seen = set()

for row in rows:
    title = (row["title"] or "").strip()
    description = (row["description"] or "").strip()
    if not title or not description or description in seen:
        continue
    seen.add(description)
    catalog.append({"id": len(catalog), "title": title, "description": description})
    if len(catalog) == limit:
        break

if len(catalog) != limit:
    raise RuntimeError(f"Ожидалось {limit} статей, получено {len(catalog)}")

path = Path("catalog.jsonl")
path.write_text(
    "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in catalog),
    encoding="utf-8",
)
print(f"{path}: {len(catalog)} статей")