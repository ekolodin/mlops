"""Сравнить ANN-индексы на одних эмбеддингах: Recall, время и размер."""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import faiss
import matplotlib
matplotlib.use("Agg")  # Графики сохраняются и при запуске без GUI.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from annoy import AnnoyIndex

ROOT = Path(__file__).resolve().parent
SEED = 42
K = 10
REPEATS = 3
NLIST = 64
PQ_BLOCKS = 24
RERANK_CANDIDATES = 100


def recall_at_k(found, exact):
    """Доля точных top-k среди найденных ID; -1 означает пропущенного соседа."""
    hits = [len(set(row[row >= 0]) & set(reference))
            for row, reference in zip(found, exact)]
    return float(np.mean(hits) / exact.shape[1])


def intent_accuracy(found, base_labels, query_labels):
    """Предсказать интент по первому соседу; отсутствие ответа считать ошибкой."""
    first = found[:, 0]
    predictions = np.full(len(first), "<missing>", dtype=object)
    present = first >= 0
    predictions[present] = base_labels[first[present]]
    return float(np.mean(predictions == query_labels))


def measure_search(search_one, queries):
    """Прогреть индекс и измерить последовательные запросы через Python API."""
    for query in queries[:20]:
        search_one(query, K)
    found = np.full((len(queries), K), -1, dtype=np.int64)
    times_ms = []
    rng = np.random.default_rng(SEED)
    for _ in range(REPEATS):
        for i in rng.permutation(len(queries)):
            start = perf_counter()
            ids = search_one(queries[i], K)
            times_ms.append((perf_counter() - start) * 1000)
            found[i, :len(ids)] = ids
    return found, {
        "p50_ms": float(np.percentile(times_ms, 50)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "qps": float(1000 / np.mean(times_ms)),
    }


def evaluate(search_one, queries, exact, base_labels, query_labels):
    """Подсчитать качество вне таймера поиска."""
    found, timing = measure_search(search_one, queries)
    return {**timing, "recall@10": recall_at_k(found, exact),
            "accuracy@1": intent_accuracy(found, base_labels, query_labels)}


def build_faiss(index, vectors):
    """Измерить train + add и размер сериализованного индекса, не RAM процесса."""
    start = perf_counter()
    if not index.is_trained:
        index.train(vectors)
    index.add(vectors)
    build_s = perf_counter() - start
    size_mib = faiss.serialize_index(index).nbytes / 2**20
    return {"index": index, "build_s": build_s, "index_MiB": size_mib}


def build_indexes(xb, requested, output_dir):
    """Построить каждый индекс один раз; параметры обхода изменим при поиске."""
    d = xb.shape[1]
    indexes = {"Flat": build_faiss(faiss.IndexFlatL2(d), xb)}
    settings = {"Flat": [0]}

    if requested in ("all", "annoy"):
        start = perf_counter()
        index = AnnoyIndex(d, "euclidean")
        index.set_seed(SEED)
        for i, vector in enumerate(xb):
            index.add_item(i, vector)
        index.build(20, n_jobs=1)
        build_s = perf_counter() - start
        path = output_dir / "clinc.ann"
        index.save(str(path))
        indexes["Annoy"] = {"index": index, "build_s": build_s,
                            "index_MiB": path.stat().st_size / 2**20}
        settings["Annoy"] = [100, 1000, 5000]

    if requested in ("all", "ivf"):
        index = faiss.IndexIVFFlat(faiss.IndexFlatL2(d), d, NLIST)
        index.cp.seed = SEED
        indexes["IVF"] = build_faiss(index, xb)
        settings["IVF"] = [1, 4, 16, NLIST]

    if requested in ("all", "pq"):
        assert d % PQ_BLOCKS == 0
        index = faiss.IndexIVFPQ(faiss.IndexFlatL2(d), d, NLIST, PQ_BLOCKS, 8)
        index.cp.seed = SEED
        index.pq.cp.seed = SEED
        indexes["IVF-PQ"] = build_faiss(index, xb)
        settings["IVF-PQ"] = [1, 4, 16, NLIST]
        # Тот же индекс, но для rerank дополнительно храним исходные векторы.
        indexes["IVF-PQ + rerank"] = dict(indexes["IVF-PQ"])
        indexes["IVF-PQ + rerank"]["index_MiB"] += xb.nbytes / 2**20
        settings["IVF-PQ + rerank"] = [16]

    if requested in ("all", "hnsw"):
        index = faiss.IndexHNSWFlat(d, 16)
        index.hnsw.efConstruction = 100
        indexes["HNSW"] = build_faiss(index, xb)
        settings["HNSW"] = [10, 40, 100, 200]
    return indexes, settings


def pq_rerank(index, xb, query, k):
    """Выбрать точные top-k внутри 100 кандидатов, предложенных IVF-PQ."""
    _, ids = index.search(query[None, :], RERANK_CANDIDATES)
    candidates = ids[0][ids[0] >= 0]
    distances = np.sum((xb[candidates] - query) ** 2, axis=1)
    return candidates[np.argsort(distances)[:k]]


def configured_search(method, index, setting, xb):
    """Установить бюджет обхода; возвращённую функцию вызываем сразу."""
    setting = int(setting)
    if method == "Annoy":
        return lambda query, k: np.asarray(
            index.get_nns_by_vector(query, k, search_k=setting), dtype=np.int64
        )
    if method in ("IVF", "IVF-PQ", "IVF-PQ + rerank"):
        index.nprobe = setting
    if method == "HNSW":
        index.hnsw.efSearch = setting
    if method == "IVF-PQ + rerank":
        return lambda query, k: pq_rerank(index, xb, query, k)
    return lambda query, k: index.search(query[None, :], k)[1][0]


def benchmark_validation(indexes, settings, data, exact):
    """Прогнать настройки на validation; test не участвует в подборе."""
    rows = []
    for method, values in settings.items():
        record = indexes[method]
        for setting in values:
            print(f"Validation: {method}, setting={setting}", flush=True)
            search = configured_search(method, record["index"], setting, data["x_base"])
            metrics = evaluate(search, data["x_valid"], exact,
                               data["y_base"], data["y_valid"])
            rows.append({"method": method, "setting": setting,
                         "build_s": record["build_s"], "index_MiB": record["index_MiB"],
                         **metrics})
    return pd.DataFrame(rows)


def select_settings(validation, target_recall):
    """Выбрать минимальный p95 при заданном Recall отдельно для каждого метода."""
    rows = []
    for _, group in validation.groupby("method", sort=False):
        feasible = group[group["recall@10"] >= target_recall]
        if len(feasible):
            best = feasible.sort_values("p95_ms").iloc[0].copy()
        else:
            # Не выдаём лучшую из плохих конфигураций за прошедшую порог.
            best = group.sort_values(
                ["recall@10", "p95_ms"], ascending=[False, True]
            ).iloc[0].copy()
        best["passed_on_valid"] = bool(len(feasible))
        rows.append(best)
    return pd.DataFrame(rows).reset_index(drop=True)


def benchmark_test(indexes, selected, data, exact, target_recall):
    """Проверить зафиксированные настройки на test без повторного подбора."""
    rows = []
    for _, row in selected.iterrows():
        method = row["method"]
        search = configured_search(
            method, indexes[method]["index"], row["setting"], data["x_base"]
        )
        metrics = evaluate(search, data["x_test"], exact, data["y_base"], data["y_test"])
        rows.append({"method": method, "setting": int(row["setting"]),
                     "build_s": row["build_s"], "index_MiB": row["index_MiB"],
                     "passed_on_valid": row["passed_on_valid"], **metrics})
    summary = pd.DataFrame(rows)
    summary["passed_on_test"] = summary["recall@10"] >= target_recall
    flat_p95 = summary.loc[summary.method == "Flat", "p95_ms"].iloc[0]
    summary["speedup_p95"] = flat_p95 / summary.p95_ms
    return summary


def save_plots(validation, summary, target_recall, output_dir, prefix):
    """Сохранить компромисс Recall–latency и стоимость хранения индексов."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for method, group in validation.groupby("method", sort=False):
        ax.plot(group["recall@10"], group.p95_ms, "o-", label=method)
    ax.axvline(target_recall, color="gray", linestyle="--")
    ax.set(xlabel="Recall@10", ylabel="p95, мс (batch=1)", yscale="log")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.savefig(output_dir / f"{prefix}_recall_latency.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3))
    ax.barh(summary.method, summary.index_MiB, color="#165DA8")
    ax.set(xlabel="Индекс + необходимые исходные векторы, MiB")
    fig.savefig(output_dir / f"{prefix}_storage.png", bbox_inches="tight")
    plt.close(fig)


def benchmark_batches(flat, queries):
    """Отдельно измерить среднее время на запрос при разных batch, без очереди."""
    rows = []
    for batch_size in [1, 32, 128]:
        flat.search(queries[:batch_size], K)
        durations = []
        for _ in range(REPEATS):
            start = perf_counter()
            for offset in range(0, len(queries), batch_size):
                flat.search(queries[offset:offset + batch_size], K)
            durations.append(perf_counter() - start)
        seconds = float(np.median(durations))
        rows.append({"batch": batch_size, "mean_ms_per_query": seconds * 1000 / len(queries),
                     "queries_per_second": len(queries) / seconds})
    return pd.DataFrame(rows)


def print_neighbors(data, distances, ids):
    """Показать исходный текст запроса и пять точных соседей с их интентами."""
    print("\nЗапрос:", data["text_valid"][0], "| Интент:", data["y_valid"][0])
    neighbors = pd.DataFrame({
        "L2²": distances[0, :5], "text": data["text_base"][ids[0, :5]],
        "intent": data["y_base"][ids[0, :5]],
    })
    print(neighbors.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--index", choices=["all", "flat", "annoy", "ivf", "pq", "hnsw"], default="all")
    parser.add_argument("--target-recall", type=float, default=0.90)
    parser.add_argument("--batch", action="store_true", help="Дополнительно сравнить batch 1, 32, 128")
    args = parser.parse_args()
    if not 0 < args.target_recall <= 1:
        parser.error("--target-recall должен быть в интервале (0, 1].")
    data_path = args.data_dir / "embeddings.npz"
    if not data_path.exists():
        parser.error("Нет embeddings.npz. Сначала запустите prepare_embeddings.py.")

    with np.load(data_path, allow_pickle=False) as archive:
        data = dict(archive)
    faiss.omp_set_num_threads(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"База: {data['x_base'].shape}; один поток FAISS; k={K}", flush=True)
    indexes, settings = build_indexes(data["x_base"], args.index, args.output_dir)
    flat = indexes["Flat"]["index"]
    distances, exact_valid = flat.search(data["x_valid"], K)
    _, exact_test = flat.search(data["x_test"], K)
    print_neighbors(data, distances, exact_valid)

    validation = benchmark_validation(indexes, settings, data, exact_valid)
    selected = select_settings(validation, args.target_recall)
    summary = benchmark_test(indexes, selected, data, exact_test, args.target_recall)
    print("\nВсе настройки, validation:")
    print(validation.round(3).to_string(index=False))
    print("\nВыбранные настройки, test:")
    print(summary.round(3).to_string(index=False))

    prefix = args.index
    validation.to_csv(args.output_dir / f"{prefix}_validation.csv", index=False)
    summary.to_csv(args.output_dir / f"{prefix}_test.csv", index=False)
    save_plots(validation, summary, args.target_recall, args.output_dir, prefix)
    if args.batch:
        batches = benchmark_batches(flat, data["x_test"])
        batches.to_csv(args.output_dir / f"{prefix}_batch.csv", index=False)
        print("\nFlat: batch-обработка (среднее время на запрос, не p95):")
        print(batches.round(3).to_string(index=False))

    environment = {
        "python": platform.python_version(), "platform": platform.platform(),
        "versions": {name: version(name) for name in ["faiss-cpu", "annoy", "numpy", "pandas"]},
        "embedding_metadata": json.loads((args.data_dir / "embeddings.json").read_text()),
        "k": K, "repeats": REPEATS, "faiss_threads": 1,
        "target_recall": args.target_recall, "index": args.index,
    }
    (args.output_dir / f"{prefix}_environment.json").write_text(json.dumps(environment, indent=2))
    print(f"\nCSV и графики: {args.output_dir}")


if __name__ == "__main__":
    main()
