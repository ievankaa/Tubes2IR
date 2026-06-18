import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

from .evaluation import evaluate_rankings
from .indexing import build_index, load_documents, load_qrels, load_queries
from .models import BIMModel, BM10Model, BM25Model, TwoPoissonModel


def build_models(index_data, k1: float, b: float):
    return {
        "bim": BIMModel(index_data),
        "two_poisson": TwoPoissonModel(index_data),
        "bm25": BM25Model(index_data, k1=k1, b=b),
        "bm10": BM10Model(index_data, k1=k1),
    }


def write_ranking_csv(path: Path, rows: List[Tuple[str, int, str, float, str]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["query_id", "rank", "doc_id", "score", "title"])
        writer.writerows(rows)


def print_ranking(model_name: str, query: str, ranking, index_data):
    print(f"\nMODEL: {model_name}")
    print(f"QUERY: {query}")
    print("rank | doc_id | score    | title")
    print("-----+--------+----------+------------------------------")
    for rank, (doc_id, score) in enumerate(ranking, start=1):
        title = index_data.documents[doc_id].title[:40]
        print(f"{rank:>4} | {doc_id:<6} | {score:>8.4f} | {title}")


def main():
    parser = argparse.ArgumentParser(description="Probabilistic IR from scratch: BIM, Two-Poisson, BM25, BM10")
    parser.add_argument("--data_dir", default="data", help="Directory containing documents.csv, queries.csv, qrels.csv")
    parser.add_argument("--model", default="all", choices=["all", "bim", "two_poisson", "bm25", "bm10"])
    parser.add_argument("--query", default=None, help="Ad-hoc query text. If omitted, all queries.csv entries are evaluated.")
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--k1", type=float, default=1.5)
    parser.add_argument("--b", type=float, default=0.75)
    args = parser.parse_args()

    root = Path.cwd()
    data_dir = root / args.data_dir
    results_dir = root / "results"
    documents = load_documents(str(data_dir / "documents.csv"))
    queries = load_queries(str(data_dir / "queries.csv"))
    qrels = load_qrels(str(data_dir / "qrels.csv"))
    index_data = build_index(documents)

    print("Index summary")
    print(f"Documents : {index_data.N}")
    print(f"Vocabulary: {len(index_data.vocabulary())}")
    print(f"Total terms after preprocessing: {index_data.total_terms}")
    print(f"Average document length: {index_data.avgdl:.2f}")

    models = build_models(index_data, k1=args.k1, b=args.b)
    selected_model_keys = list(models.keys()) if args.model == "all" else [args.model]

    if args.query:
        for key in selected_model_keys:
            model = models[key]
            ranking = model.rank(args.query, top_k=args.top_k)
            print_ranking(model.name, args.query, ranking, index_data)
        return

    evaluation_rows: List[Dict[str, str]] = []
    for key in selected_model_keys:
        model = models[key]
        ranking_rows = []
        rankings_by_query = {}
        for qid, qtext in queries:
            ranking = model.rank(qtext, top_k=max(args.top_k, index_data.N))
            rankings_by_query[qid] = ranking
            for rank, (doc_id, score) in enumerate(ranking[: args.top_k], start=1):
                ranking_rows.append((qid, rank, doc_id, f"{score:.6f}", index_data.documents[doc_id].title))
            if qid == queries[0][0]:
                print_ranking(model.name, qtext, ranking[: args.top_k], index_data)

        write_ranking_csv(results_dir / "rankings" / f"ranking_{key}.csv", ranking_rows)
        metrics = evaluate_rankings(rankings_by_query, qrels, k=10)
        row = {"model": model.name, **{metric: f"{value:.4f}" for metric, value in metrics.items()}}
        evaluation_rows.append(row)

    results_dir.mkdir(exist_ok=True)
    summary_path = results_dir / "evaluation_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as handle:
        fieldnames = ["model", "P@10", "Recall@10", "MAP", "MRR", "nDCG@10"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(evaluation_rows)

    print("\nEvaluation summary")
    print("model        | P@10  | Recall@10 | MAP   | MRR   | nDCG@10")
    print("-------------+-------+-----------+-------+-------+--------")
    for row in evaluation_rows:
        print(f"{row['model']:<12} | {row['P@10']:<5} | {row['Recall@10']:<9} | {row['MAP']:<5} | {row['MRR']:<5} | {row['nDCG@10']:<7}")
    print(f"\nSaved: {summary_path}")


if __name__ == "__main__":
    main()
