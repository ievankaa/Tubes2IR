import math
from typing import Dict, Iterable, List, Tuple

Ranking = List[Tuple[str, float]]
Qrels = Dict[str, Dict[str, int]]


def relevant_docs(qrels: Qrels, query_id: str) -> set[str]:
    return {doc_id for doc_id, rel in qrels.get(query_id, {}).items() if rel > 0}


def precision_at_k(ranking: Ranking, relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top = ranking[:k]
    if not top:
        return 0.0
    hits = sum(1 for doc_id, _ in top if doc_id in relevant)
    return hits / k


def recall_at_k(ranking: Ranking, relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    top = ranking[:k]
    hits = sum(1 for doc_id, _ in top if doc_id in relevant)
    return hits / len(relevant)


def average_precision(ranking: Ranking, relevant: set[str]) -> float:
    if not relevant:
        return 0.0
    score = 0.0
    hits = 0
    for i, (doc_id, _) in enumerate(ranking, start=1):
        if doc_id in relevant:
            hits += 1
            score += hits / i
    return score / len(relevant)


def reciprocal_rank(ranking: Ranking, relevant: set[str]) -> float:
    for i, (doc_id, _) in enumerate(ranking, start=1):
        if doc_id in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranking: Ranking, relevant: set[str], k: int) -> float:
    dcg = 0.0
    for i, (doc_id, _) in enumerate(ranking[:k], start=1):
        rel = 1.0 if doc_id in relevant else 0.0
        dcg += rel / math.log2(i + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    if idcg == 0:
        return 0.0
    return dcg / idcg


def evaluate_rankings(rankings_by_query: Dict[str, Ranking], qrels: Qrels, k: int = 10) -> Dict[str, float]:
    query_ids = [qid for qid in rankings_by_query if relevant_docs(qrels, qid)]
    if not query_ids:
        return {"P@10": 0.0, "Recall@10": 0.0, "MAP": 0.0, "MRR": 0.0, "nDCG@10": 0.0}

    p_values = []
    r_values = []
    ap_values = []
    rr_values = []
    ndcg_values = []
    for qid in query_ids:
        ranking = rankings_by_query[qid]
        relevant = relevant_docs(qrels, qid)
        p_values.append(precision_at_k(ranking, relevant, k))
        r_values.append(recall_at_k(ranking, relevant, k))
        ap_values.append(average_precision(ranking, relevant))
        rr_values.append(reciprocal_rank(ranking, relevant))
        ndcg_values.append(ndcg_at_k(ranking, relevant, k))

    def mean(values: List[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    return {
        "P@10": mean(p_values),
        "Recall@10": mean(r_values),
        "MAP": mean(ap_values),
        "MRR": mean(rr_values),
        "nDCG@10": mean(ndcg_values),
    }
