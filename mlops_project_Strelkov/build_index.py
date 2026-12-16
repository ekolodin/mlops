import argparse
import csv
import hashlib
import time

import faiss
import requests

from common import DATA, encode, load_model

SOURCE = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/555590db4219b1243abb1918effd6a7425a2d75f/data/ag_news_csv/train.csv"
SHA256 = "76a0a2d2f92b286371fe4d4044640910a04a803fdd2538e0f3f29a5c6f6b672e"
MODEL = "https://huggingface.co/minishlab/potion-base-8M/resolve/bf8b056651a2c21b8d2565580b8569da283cab23"


def download(url, path):
    if not path.exists():
        print("Скачиваю", path)
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        path.write_bytes(response.content)


def prepare_news(limit):
    source = DATA / "train.csv"
    download(SOURCE, source)
    if hashlib.sha256(source.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"Контрольная сумма {source} не совпала")

    # Ключи словаря сохраняют порядок статей в исходном CSV.
    news = {}
    with source.open(encoding="utf-8", newline="") as src:
        for _, title, text in csv.reader(src):
            text = " ".join(text.replace("\\", " ").split())
            if text:
                news.setdefault(text, title)
            if len(news) == limit:
                break
    if len(news) < limit:
        raise ValueError("Недостаточно уникальных описаний")

    with (DATA / "news.csv").open("w", encoding="utf-8", newline="") as dst:
        writer = csv.writer(dst)
        writer.writerow(["title", "description"])
        for text, title in news.items():
            writer.writerow([title, text])
    return list(news)


def build(limit):
    start = time.perf_counter()
    (DATA / "model").mkdir(parents=True, exist_ok=True)
    for name in ["tokenizer.json", "model.safetensors"]:
        download(f"{MODEL}/{name}", DATA / "model" / name)
    texts = prepare_news(limit)
    model = load_model()
    index = faiss.IndexFlatIP(256)
    for i in range(0, limit, 1000):
        index.add(encode(model, texts[i:i + 1000]))

    path = DATA / "news.faiss"
    faiss.write_index(index, str(path))
    print(f"Векторов: {index.ntotal}, размерность: {index.d}, уникальных ID: {len(texts)}")
    print(f"Индекс: {path.stat().st_size / 2**20:.2f} МиБ, время: {time.perf_counter() - start:.2f} с")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, choices=[1000, 100_000], default=100_000)
    build(parser.parse_args().limit)
