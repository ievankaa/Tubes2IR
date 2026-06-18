import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from .preprocessing import tokenize


@dataclass
class Document:
    doc_id: str
    title: str
    text: str


@dataclass
class IndexData:
    documents: Dict[str, Document]
    doc_tokens: Dict[str, List[str]]
    inverted_index: Dict[str, Dict[str, int]]
    doc_lengths: Dict[str, int]
    collection_frequency: Dict[str, int]
    avgdl: float
    total_terms: int

    @property
    def N(self) -> int:
        return len(self.documents)

    def tf(self, term: str, doc_id: str) -> int:
        return self.inverted_index.get(term, {}).get(doc_id, 0)

    def df(self, term: str) -> int:
        return len(self.inverted_index.get(term, {}))

    def vocabulary(self) -> List[str]:
        return sorted(self.inverted_index.keys())


def load_documents(path: str) -> Dict[str, Document]:
    documents: Dict[str, Document] = {}
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"doc_id", "title", "text"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing document columns: {sorted(missing)}")
        for row in reader:
            doc_id = row["doc_id"].strip()
            if not doc_id:
                continue
            documents[doc_id] = Document(doc_id=doc_id, title=row.get("title", "").strip(), text=row["text"].strip())
    if not documents:
        raise ValueError("No documents loaded.")
    return documents


def load_queries(path: str) -> List[Tuple[str, str]]:
    queries: List[Tuple[str, str]] = []
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"query_id", "query_text"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing query columns: {sorted(missing)}")
        for row in reader:
            qid = row["query_id"].strip()
            qtext = row["query_text"].strip()
            if qid and qtext:
                queries.append((qid, qtext))
    if not queries:
        raise ValueError("No queries loaded.")
    return queries


def load_qrels(path: str) -> Dict[str, Dict[str, int]]:
    qrels: Dict[str, Dict[str, int]] = defaultdict(dict)
    p = Path(path)
    if not p.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"query_id", "doc_id", "relevance"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing qrels columns: {sorted(missing)}")
        for row in reader:
            qid = row["query_id"].strip()
            doc_id = row["doc_id"].strip()
            relevance = int(row["relevance"])
            qrels[qid][doc_id] = relevance
    return dict(qrels)


def build_index(documents: Dict[str, Document]) -> IndexData:
    inverted_index: Dict[str, Dict[str, int]] = defaultdict(dict)
    doc_tokens: Dict[str, List[str]] = {}
    doc_lengths: Dict[str, int] = {}
    collection_frequency: Counter[str] = Counter()

    for doc_id, document in documents.items():
        tokens = tokenize(f"{document.title} {document.text}")
        doc_tokens[doc_id] = tokens
        doc_lengths[doc_id] = len(tokens)
        term_counts = Counter(tokens)
        collection_frequency.update(term_counts)
        for term, tf in term_counts.items():
            inverted_index[term][doc_id] = tf

    total_terms = sum(doc_lengths.values())
    avgdl = total_terms / max(1, len(documents))

    return IndexData(
        documents=documents,
        doc_tokens=doc_tokens,
        inverted_index={term: dict(postings) for term, postings in inverted_index.items()},
        doc_lengths=doc_lengths,
        collection_frequency=dict(collection_frequency),
        avgdl=avgdl,
        total_terms=total_terms,
    )
