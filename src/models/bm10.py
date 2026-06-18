from .bm25 import BM25Model
from ..indexing import IndexData


class BM10Model(BM25Model):
    """BM10 as a BM-family variant without document length normalization.

    Operationally implemented as BM25 with b = 0. This keeps tf saturation via k1,
    but removes the avgdl/doc_length factor, making it suitable for comparison with BM25.
    """

    name = "BM10"

    def __init__(self, index_data: IndexData, k1: float = 1.5):
        super().__init__(index_data=index_data, k1=k1, b=0.0)
