from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Dict, List

MARKERS = {"T", "A", "B", "W"}

def clean_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()

def parse_documents(path: Path) -> List[Dict[str, str]]:
    docs: List[Dict[str, str]] = []
    current = None
    section = None
    with path.open(encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if line.startswith(".I"):
                if current:
                    docs.append(current)
                current = {"doc_id": line.split(maxsplit=1)[1].strip(), "title": "", "author": "", "bib": "", "text": ""}
                section = None
            elif line.startswith(".") and len(line) >= 2 and line[1] in MARKERS:
                section = line[1]
            elif current is not None and section:
                key = {"T": "title", "A": "author", "B": "bib", "W": "text"}[section]
                current[key] += (" " if current[key] else "") + line.strip()
    if current:
        docs.append(current)
    return docs

def parse_queries(path: Path) -> List[Dict[str, str]]:
    entries: List[Dict[str, str]] = []
    current = None
    section = None
    with path.open(encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if line.startswith(".I"):
                if current:
                    entries.append(current)
                current = {"original_query_id": line.split(maxsplit=1)[1].strip(), "query_text": ""}
                section = None
            elif line.startswith(".") and len(line) >= 2 and line[1] == "W":
                section = "W"
            elif current is not None and section == "W":
                current["query_text"] += (" " if current["query_text"] else "") + line.strip()
    if current:
        entries.append(current)

    for index, row in enumerate(entries, start=1):
        row["query_id"] = str(index)
        row["query_text"] = clean_space(row["query_text"])
    return entries


def read_qrels(path: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with path.open(encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            query_id, doc_id, grade = parts[:3]
            grade_int = int(grade)
            rows.append({
                "query_id": query_id,
                "doc_id": doc_id,
                "relevance": "1" if grade_int > 0 else "0",
                "original_grade": str(grade_int),
            })
    return rows


def choose_queries(qrels: List[Dict[str, str]], num_docs: int, num_queries: int) -> List[str]:
    selected: List[str] = []
    for qid in sorted({row["query_id"] for row in qrels}, key=lambda x: int(x)):
        relevant_in_subset = [
            row for row in qrels
            if row["query_id"] == qid and row["relevance"] == "1" and int(row["doc_id"]) <= num_docs
        ]
        if relevant_in_subset:
            selected.append(qid)
        if len(selected) >= num_queries:
            break
    return selected


def write_csvs(base_dir: Path, num_docs: int, num_queries: int) -> None:
    raw_dir = base_dir / "raw_cranfield"
    docs = parse_documents(raw_dir / "cran.all.1400")
    queries = parse_queries(raw_dir / "cran.qry")
    qrels = read_qrels(raw_dir / "cranqrel")

    docs = [doc for doc in docs if int(doc["doc_id"]) <= num_docs]
    selected_query_ids = set(choose_queries(qrels, num_docs=num_docs, num_queries=num_queries))
    queries = [query for query in queries if query["query_id"] in selected_query_ids]
    qrels = [row for row in qrels if row["query_id"] in selected_query_ids and int(row["doc_id"]) <= num_docs]

    with (base_dir / "documents.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["doc_id", "title", "text"])
        writer.writeheader()
        for doc in docs:
            text = " ".join(part for part in [doc.get("author", ""), doc.get("bib", ""), doc.get("text", "")] if part)
            writer.writerow({"doc_id": doc["doc_id"], "title": clean_space(doc["title"]), "text": clean_space(text)})

    with (base_dir / "queries.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["query_id", "original_query_id", "query_text"])
        writer.writeheader()
        for query in queries:
            writer.writerow({"query_id": query["query_id"], "original_query_id": query["original_query_id"], "query_text": query["query_text"]})

    with (base_dir / "qrels.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["query_id", "doc_id", "relevance", "original_grade"])
        writer.writeheader()
        writer.writerows(qrels)

    print(f"Wrote {len(docs)} documents, {len(queries)} queries, and {len(qrels)} qrels rows.")
    print(f"Selected query ids: {', '.join(query['query_id'] for query in queries)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_docs", type=int, default=200)
    parser.add_argument("--num_queries", type=int, default=10)
    args = parser.parse_args()
    write_csvs(Path(__file__).resolve().parent, args.num_docs, args.num_queries)

if __name__ == "__main__":
    main()
