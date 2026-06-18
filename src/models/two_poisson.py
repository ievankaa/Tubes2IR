import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

from ..indexing import IndexData
from ..preprocessing import tokenize

EPS = 1e-12


@dataclass
class PoissonParams:
    lambda_elite: float
    lambda_non_elite: float
    pi: float


class TwoPoissonModel:
    """Two-Poisson model with EM-estimated elite/non-elite term frequency classes."""

    name = "Two-Poisson"

    def __init__(self, index_data: IndexData, max_iter: int = 40, tolerance: float = 1e-5):
        self.index = index_data
        self.max_iter = max_iter
        self.tolerance = tolerance
        self._cache: Dict[str, PoissonParams] = {}

    @staticmethod
    def _log_poisson_pmf(x: int, lambd: float) -> float:
        lambd = max(lambd, EPS)
        return -lambd + x * math.log(lambd) - math.lgamma(x + 1)

    @staticmethod
    def _logsumexp(a: float, b: float) -> float:
        m = max(a, b)
        return m + math.log(math.exp(a - m) + math.exp(b - m))

    def _tf_vector(self, term: str) -> List[int]:
        return [self.index.tf(term, doc_id) for doc_id in self.index.documents]

    def estimate_params(self, term: str) -> PoissonParams:
        if term in self._cache:
            return self._cache[term]

        counts = self._tf_vector(term)
        if not counts or max(counts) == 0:
            params = PoissonParams(lambda_elite=EPS, lambda_non_elite=EPS, pi=EPS)
            self._cache[term] = params
            return params

        nonzero = [x for x in counts if x > 0]
        mean_all = sum(counts) / len(counts)
        mean_nonzero = sum(nonzero) / len(nonzero)

        lambda_elite = max(mean_nonzero, mean_all + EPS)
        lambda_non_elite = max(mean_all * 0.25, EPS)
        pi = min(max(len(nonzero) / len(counts), 0.05), 0.95)

        last_ll = None
        for _ in range(self.max_iter):
            responsibilities: List[float] = []
            ll = 0.0
            for x in counts:
                log_elite = math.log(max(pi, EPS)) + self._log_poisson_pmf(x, lambda_elite)
                log_non = math.log(max(1.0 - pi, EPS)) + self._log_poisson_pmf(x, lambda_non_elite)
                denom = self._logsumexp(log_elite, log_non)
                responsibilities.append(math.exp(log_elite - denom))
                ll += denom

            sum_resp = sum(responsibilities)
            sum_non_resp = len(counts) - sum_resp
            if sum_resp <= EPS or sum_non_resp <= EPS:
                break

            lambda_elite = max(sum(r * x for r, x in zip(responsibilities, counts)) / sum_resp, EPS)
            lambda_non_elite = max(sum((1.0 - r) * x for r, x in zip(responsibilities, counts)) / sum_non_resp, EPS)
            pi = min(max(sum_resp / len(counts), EPS), 1.0 - EPS)

            if last_ll is not None and abs(ll - last_ll) < self.tolerance:
                break
            last_ll = ll

        if lambda_elite < lambda_non_elite:
            lambda_elite, lambda_non_elite = lambda_non_elite, lambda_elite
            pi = 1.0 - pi

        params = PoissonParams(lambda_elite=lambda_elite, lambda_non_elite=lambda_non_elite, pi=pi)
        self._cache[term] = params
        return params

    def score(self, query: str, doc_id: str) -> float:
        score = 0.0
        for term in tokenize(query):
            params = self.estimate_params(term)
            tf = self.index.tf(term, doc_id)
            # Log likelihood ratio of elite vs non-elite term-generation classes.
            score += self._log_poisson_pmf(tf, params.lambda_elite) - self._log_poisson_pmf(tf, params.lambda_non_elite)
        return score

    def rank(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        scores = [(doc_id, self.score(query, doc_id)) for doc_id in self.index.documents]
        scores.sort(key=lambda item: (-item[1], item[0]))
        return scores[:top_k]
