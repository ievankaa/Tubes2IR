import math
from typing import Dict, Iterable, List, Set, Tuple

from ..indexing import IndexData
from ..preprocessing import tokenize


class BIMModel:
    """Binary Independence Model using query terms as binary evidence."""

    name = "BIM"

    def __init__(self, index_data: IndexData):
        self.index = index_data

    def score(self, query: str, doc_id: str) -> float:
        query_terms: Set[str] = set(tokenize(query))
        score = 0.0
        for term in query_terms:
            if self.index.tf(term, doc_id) <= 0:
                continue
            df = self.index.df(term)
            if df == 0:
                continue
            # BIM scenario without relevance judgment: p_t = 0.5, u_t = df/N.
            score += math.log((0.5 * self.index.N) / df)
        return score

    def rank(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        scores = [(doc_id, self.score(query, doc_id)) for doc_id in self.index.documents]
        scores.sort(key=lambda item: (-item[1], item[0]))
        return scores[:top_k]
