from collections import Counter

import pytest
import requests

from client import search
from common import encode, load_model, load_news

KNOWN_IDS = range(9_999, 100_000, 10_000)
# Заголовок и описание с одним ID относятся к одной статье AG News.
TITLE_IDS = [0, 10_000, 20_000, 30_000, 40_000, 50_000, 60_000, 70_000, 80_000, 90_000]


@pytest.fixture(scope="module")
def news():
    rows = load_news()
    assert len(rows) == 100_000
    return rows


@pytest.fixture(scope="module")
def twins(news):
    # Описания, которые отличаются только регистром, дают одинаковые векторы
    counts = Counter(row["description"].casefold() for row in news)
    return {i for i, row in enumerate(news) if counts[row["description"].casefold()] > 1}


@pytest.fixture(scope="module")
def model():
    return load_model()


def test_wrong_dimension(news, model):
    vector = encode(model, [news[0]["description"]])[0]
    with pytest.raises(requests.HTTPError) as error:
        search(vector[:-1])
    assert error.value.response.status_code == 400
    assert search(vector)[0] == 0


@pytest.mark.parametrize("article_id", KNOWN_IDS)
def test_known_article(news, model, twins, article_id):
    assert article_id not in twins
    vector = encode(model, [news[article_id]["description"]])[0]
    ids = search(vector)
    assert len(ids) == len(set(ids)) == 5
    assert all(0 <= i < len(news) for i in ids)
    assert ids[0] == article_id


def test_titles(news, model):
    descriptions = {row["description"].strip().casefold() for row in news}
    titles = [news[i]["title"] for i in TITLE_IDS]
    assert len(set(titles)) == len(TITLE_IDS) >= 10
    assert all(title.strip().casefold() not in descriptions for title in titles)

    hits = 0
    for expected, title in zip(TITLE_IDS, titles):
        ids = search(encode(model, [title])[0])
        hit = expected in ids
        hits += hit
        print(f"{'OK' if hit else 'Промах'} | {expected} | {title} -> {ids}")
    print(f"Hit@5 = {hits}/{len(TITLE_IDS)} = {hits / len(TITLE_IDS):.0%}")
