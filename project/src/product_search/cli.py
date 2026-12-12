"""Команды подготовки данных, индекса и оценки поиска."""

import argparse
import json
from pathlib import Path

from product_search.data import prepare
from product_search.download import DEFAULT_ROOT
from product_search.review import review_data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("prepare-data", help="Prepare SOP catalog and queries")
    data.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    data.add_argument("--output", type=Path, required=True)
    data.add_argument("--catalog-size", type=int, default=1000)
    data.add_argument("--queries", type=int, default=12)
    data.add_argument("--seed", type=int, default=2026)
    data.add_argument("--download", action="store_true", help="Fetch missing files from pinned mirror")
    review = commands.add_parser("review-data", help="Validate files and show query pairs")
    review.add_argument("--root", type=Path, required=True)
    review.add_argument("--prepared", type=Path, required=True)
    review.add_argument("--output", type=Path, required=True)
    embed = commands.add_parser("embed-data", help="Compute DINOv2 image embeddings on CPU")
    embed.add_argument("--root", type=Path, required=True)
    embed.add_argument("--prepared", type=Path, required=True)
    embed.add_argument("--output", type=Path, required=True)
    embed.add_argument("--batch-size", type=int, default=16)
    embed.add_argument("--threads", type=int, default=4)
    embed.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    embed.add_argument("--cache-dir", type=Path, default=Path(".cache/huggingface"))
    index = commands.add_parser("build-index", help="Build exact FAISS index from catalog vectors")
    index.add_argument("--embeddings", type=Path, required=True)
    index.add_argument("--output", type=Path, required=True)
    evaluate = commands.add_parser("evaluate-search", help="Evaluate local Hit@5 and write HTML")
    evaluate.add_argument("--root", type=Path, required=True)
    evaluate.add_argument("--prepared", type=Path, required=True)
    evaluate.add_argument("--embeddings", type=Path, required=True)
    evaluate.add_argument("--index", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    expand = commands.add_parser("expand-catalog", help="Keep queries and include all their product views")
    expand.add_argument("--root", type=Path, required=True)
    expand.add_argument("--base", type=Path, required=True)
    expand.add_argument("--output", type=Path, required=True)
    expand.add_argument("--catalog-size", type=int, help="Target size; defaults to base size")
    expand.add_argument("--query-selection", type=Path, help="Reviewed replacement queries and expected views")
    candidates = commands.add_parser("review-query-candidates", help="Show products for manual query selection")
    candidates.add_argument("--root", type=Path, required=True)
    candidates.add_argument("--base", type=Path, required=True)
    candidates.add_argument("--output", type=Path, required=True)
    candidates.add_argument("--categories", type=int, nargs="+", required=True)
    candidates.add_argument("--per-category", type=int, default=6)
    args = parser.parse_args()
    try:
        if args.command == "prepare-data":
            manifest = prepare(
                args.root, args.output, args.catalog_size,
                args.queries, args.seed, args.download
            )
            summary = manifest["counts"]
        elif args.command == "review-query-candidates":
            from product_search.query_candidates import review_candidates

            summary = review_candidates(
                args.root, args.base, args.output, args.categories, args.per_category,
            )
        elif args.command == "review-data":
            summary = review_data(args.root, args.prepared, args.output)
        elif args.command == "embed-data":
            from product_search.embeddings import build_embeddings

            summary = build_embeddings(
                args.root, args.prepared, args.output,
                args.batch_size, args.threads, args.cache_dir, args.device,
            )
        elif args.command == "build-index":
            from product_search.search import build_index

            report = build_index(args.embeddings, args.output)
            summary = {key: report[key] for key in (
                "count", "dimension", "unique_ids", "index_bytes",
                "build_and_reload_seconds",
            )}
        elif args.command == "expand-catalog":
            from product_search.expand_catalog import expand_catalog

            summary = expand_catalog(
                args.root, args.base, args.output, args.catalog_size, args.query_selection,
            )
        else:
            from product_search.evaluation import evaluate_search

            summary = evaluate_search(
                args.root, args.prepared, args.embeddings, args.index, args.output
            )
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"Command failed: {error}\n")
    print(json.dumps(summary, indent=2))
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
