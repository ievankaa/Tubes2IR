import math
from typing import List, Tuple

from ..indexing import IndexData
from ..preprocessing import tokenize


class BM25Model:
    """Okapi BM25 with configurable k1 and b."""

    name = "BM25"

    def __init__(self, index_data: IndexData, k1: float = 1.5, b: float = 0.75):
        if k1 <= 0:
            raise ValueError("k1 must be positive")
        if not (0 <= b <= 1):
            raise ValueError("b must be in [0, 1]")
        self.index = index_data
        self.k1 = k1
        self.b = b

    def idf(self, term: str) -> float:
        df = self.index.df(term)
        if df == 0:
            return 0.0
        return math.log(1.0 + (self.index.N - df + 0.5) / (df + 0.5))

    def score(self, query: str, doc_id: str) -> float:
        score = 0.0
        doc_len = self.index.doc_lengths.get(doc_id, 0)
        avgdl = self.index.avgdl if self.index.avgdl > 0 else 1.0
        for term in tokenize(query):
            tf = self.index.tf(term, doc_id)
            if tf <= 0:
                continue
            denominator = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / avgdl))
            numerator = tf * (self.k1 + 1.0)
            score += self.idf(term) * (numerator / denominator)
        return score

    def rank(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        scores = [(doc_id, self.score(query, doc_id)) for doc_id in self.index.documents]
        scores.sort(key=lambda item: (-item[1], item[0]))
        return scores[:top_k]
